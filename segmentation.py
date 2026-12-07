"""SegFormer (ADE20K) wall/ceiling/floor scores.

Extracted from `main.py` unchanged in behaviour: `/segment` keeps using the very
same decision rule through `wall_mask_png()` (wall score vs. the best competing
class, both upsampled to the ORIGINAL photo size, so the boundary follows the real
edge instead of a blocky low-res grid scaled up after the fact).

`class_scores()` is the new entry point for `/analyze`: instead of collapsing the
logits to a binary mask it returns per-class score maps at the *analysis* size
(the photo's own aspect ratio, long side capped at `max_side`), which is the
resolution every downstream module — planes, polygons, folds, labels — works in.
"""
from __future__ import annotations

import io

import numpy as np
import onnxruntime as ort
from PIL import Image

# ImageNet normalization (SegFormer preprocessing).
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ADE20K class indices we care about.
ADE = {"wall": 0, "floor": 3, "ceiling": 5}


class Segmenter:
    def __init__(self, path: str, threads: int = 2, input_size: int = 512, max_side: int = 768,
                 tta: bool = False):
        so = ort.SessionOptions()
        # Match the Cloud Run vCPU count (set CPU=2 in the console).
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        # SegFormer has no positional embeddings, so it accepts any H×W — but only if
        # the ONNX export declared dynamic spatial axes. Fall back to a fixed square.
        self.dynamic_hw = not all(isinstance(d, int) for d in inp.shape[2:])
        self.input_size = input_size
        self.max_side = max_side
        self.tta = tta

    def infer_size(self, w: int, h: int) -> tuple[int, int]:
        """Pick the inference resolution.

        Squashing a 4:3 or 16:9 room photo into a 512×512 square distorts every edge
        the model has to find. Instead scale the SHORTER side to `input_size`, keep the
        aspect ratio, cap the longer side, and round to multiples of 32 (the encoder's
        total downsampling stride) so the feature maps line up cleanly.
        """
        if not self.dynamic_hw:
            return self.input_size, self.input_size
        scale = self.input_size / min(w, h)
        tw, th = w * scale, h * scale
        longest = max(tw, th)
        if longest > self.max_side:
            tw, th = tw * self.max_side / longest, th * self.max_side / longest
        rnd = lambda v: max(32, int(round(v / 32)) * 32)
        return rnd(tw), rnd(th)

    def logits(self, img: Image.Image) -> np.ndarray:
        """Raw per-class logits, shape (150, h/4, w/4) of the inference size."""
        tw, th = self.infer_size(*img.size)
        arr = np.asarray(img.convert("RGB").resize((tw, th), Image.BILINEAR), np.float32) / 255.0
        x = np.ascontiguousarray(((arr - MEAN) / STD).transpose(2, 0, 1)[None], np.float32)
        logits = self.session.run(None, {self.input_name: x})[0][0]
        if self.tta:
            # Test-time augmentation: average with the horizontally-flipped run for
            # smoother, more stable wall edges at ~2x compute.
            flipped = self.session.run(None, {self.input_name: np.ascontiguousarray(x[..., ::-1])})[0][0]
            logits = (logits + flipped[..., ::-1]) * 0.5
        return logits

    @staticmethod
    def _up(score: np.ndarray, w: int, h: int) -> np.ndarray:
        """Bilinearly resize a low-res score map."""
        return np.asarray(
            Image.fromarray(np.ascontiguousarray(score, dtype=np.float32), mode="F").resize((w, h), Image.BILINEAR),
            dtype=np.float32,
        )

    def analysis_size(self, w: int, h: int) -> tuple[int, int]:
        """Size everything downstream of the model works in (long side <= max_side)."""
        scale = min(1.0, self.max_side / max(w, h))
        return max(32, int(round(w * scale))), max(32, int(round(h * scale)))

    def class_scores(self, img: Image.Image) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
        """Per-class score maps at the analysis size.

        Returns ({'wall','ceiling','floor','other'} -> (Ha, Wa) float32, (Wa, Ha)).
        'other' is the best competing (non wall/ceiling/floor) class, so a plain
        argmax over the four maps reproduces the model's own decision.
        """
        w, h = img.size
        Wa, Ha = self.analysis_size(w, h)
        lg = self.logits(img)
        out = {k: self._up(lg[i], Wa, Ha) for k, i in ADE.items()}
        rest = np.delete(lg, list(ADE.values()), axis=0).max(axis=0)
        out["other"] = self._up(rest, Wa, Ha)
        return out, (Wa, Ha)

    def wall_mask_png(self, img: Image.Image) -> bytes:
        """Legacy `/segment` output: PNG, white = wall, at the ORIGINAL image size."""
        w, h = img.size
        lg = self.logits(img)
        wall = self._up(lg[ADE["wall"]], w, h)
        others = self._up(np.delete(lg, ADE["wall"], axis=0).max(axis=0), w, h)
        mask = Image.fromarray(np.where(wall > others, 255, 0).astype(np.uint8))
        buf = io.BytesIO()
        mask.save(buf, format="PNG", optimize=True)
        return buf.getvalue()
