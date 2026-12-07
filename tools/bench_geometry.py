"""Time an exported geometry model on CPU and dump raw output shapes.

Usage: python tools/bench_geometry.py MODEL.onnx PHOTO.jpg [--size 512] [--threads 2]
                                      [--norm unit|imagenet] [--num-tokens N]
                                      [--runs 3] [--multiple 14]

Chosen config (MoGe-2 ViT-S):
  python tools/bench_geometry.py model_geometry.onnx tests/fixtures/rooms/any.jpg \
      --size 512 --threads 2 --norm unit --num-tokens 1200 --runs 7
Prefix with `/usr/bin/time -l` for peak RSS; this script does not report memory.

Deviations from the original task-A2 draft (see README "Model geometrii: decyzja"):
  * --norm {unit,imagenet}: MoGe-2's exported graph already contains the ImageNet
    mean/std subtraction (initializers `encoder.image_mean` / `encoder.image_std`),
    so it wants plain RGB in [0, 1]. Pre-normalizing here would feed it garbage.
    UniDepth v2's ONNX does not normalize internally, hence the switch.
  * MoGe-2 has a second input, the int64 scalar `num_tokens`, which sets the ViT
    token grid (base_h x base_w = num_tokens, image is resized to 14*base
    internally). The draft only fed inputs[0], which made onnxruntime raise
    "Required inputs (num_tokens) are missing". It is derived from --size so that
    the token grid matches the resized image at 14 px/patch; --num-tokens overrides.
  * UniDepth v2's ONNX has a *static* 1x3x364x644 input, so --size cannot apply;
    when the graph pins H/W to integers the photo is resized to exactly that.
  * --runs, --multiple: benchmarking knobs; defaults match the draft (3 runs,
    size rounded to a multiple of 14).
"""
import argparse
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("photo")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument(
        "--norm",
        choices=("unit", "imagenet"),
        default="unit",
        help="unit = RGB/255 (MoGe-2: graph normalizes internally); "
        "imagenet = additionally (x-mean)/std (UniDepth v2)",
    )
    ap.add_argument("--multiple", type=int, default=14, help="round H/W to a multiple of this")
    ap.add_argument(
        "--num-tokens",
        type=int,
        default=None,
        help="MoGe-2 only; default = (H/14)*(W/14) of the resized image",
    )
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(args.model, sess_options=so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    for i in sess.get_inputs():
        print("input", i.name, i.shape, i.type)
    for o in sess.get_outputs():
        print("output", o.name, o.shape, o.type)

    img = Image.open(args.photo).convert("RGB")
    w, h = img.size
    fixed_h, fixed_w = inp.shape[2], inp.shape[3]
    if isinstance(fixed_h, int) and isinstance(fixed_w, int):
        tw, th = fixed_w, fixed_h  # static graph (UniDepth v2): --size does not apply
        print(f"static input shape, ignoring --size {args.size}")
    else:
        scale = args.size / min(w, h)
        m = args.multiple
        tw, th = int(round(w * scale / m) * m), int(round(h * scale / m) * m)
    arr = np.asarray(img.resize((tw, th), Image.BILINEAR), np.float32) / 255.0
    if args.norm == "imagenet":
        arr = (arr - MEAN) / STD
    arr = arr.transpose(2, 0, 1)[None]
    x = np.ascontiguousarray(arr, np.float32)

    feed = {inp.name: x}
    for i in sess.get_inputs()[1:]:
        if i.name == "num_tokens":
            n = args.num_tokens if args.num_tokens is not None else (th // 14) * (tw // 14)
            feed[i.name] = np.array(n, np.int64)
            print("num_tokens", n)
        else:
            raise SystemExit(f"unhandled extra input: {i.name} {i.shape} {i.type}")

    sess.run(None, feed)  # warm-up
    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        outs = sess.run(None, feed)
        times.append(time.perf_counter() - t0)
    print(f"{tw}x{th}: median {np.median(times):.2f}s  min {min(times):.2f}s")
    for o, v in zip(sess.get_outputs(), outs):
        print(o.name, v.shape, v.dtype, float(np.nanmin(v)), float(np.nanmax(v)))


if __name__ == "__main__":
    main()
