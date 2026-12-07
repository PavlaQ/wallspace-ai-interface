FROM python:3.11-slim

WORKDIR /app

# onnxruntime needs OpenMP at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the model into the image at build time → no runtime dependency on
# Hugging Face, deterministic deploys. Pinned to an exact HF revision + sha256 (same
# pattern as the geometry model below): `resolve/main` would silently change the
# weights under us on any upstream push. Default is full precision (best quality);
# override with --build-arg MODEL_FILE=model_quantized.onnx for a smaller/faster
# image at a small quality cost — then MODEL_SHA256 must be overridden too, or the
# build fails on purpose.
ARG MODEL_FILE=model.onnx
ARG MODEL_REPO=Xenova/segformer-b4-finetuned-ade-512-512
ARG MODEL_REVISION=0f92f0b465567a1a1f004ec33110992b6158edbc
ARG MODEL_SHA256=936ab0904982dc98f625b412c55089be64d70ef77ba8a4122bcde0298ad076f8
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://huggingface.co/${MODEL_REPO}/resolve/${MODEL_REVISION}/onnx/${MODEL_FILE}', 'model.onnx')" \
    && echo "${MODEL_SHA256}  model.onnx" | sha256sum -c -

# Geometry model (MoGe-2 ViT-S, normal head): pinned HF revision + sha256 so a
# build never silently picks up a different file. Cloud Build passes this as
# --build-arg via the `_GEOMETRY_MODEL_URL` substitution once the file is mirrored
# to our own GCS bucket (see README "Model geometrii"); if the pinned file ever
# changes, update GEOMETRY_MODEL_SHA256 too or the build fails on purpose.
ARG GEOMETRY_MODEL_URL=https://huggingface.co/Ruicheng/moge-2-vits-normal-onnx/resolve/e50ffda41565591092adea54c6ac83d6212e1e23/model.onnx
ARG GEOMETRY_MODEL_SHA256=24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0
RUN python -c "import urllib.request; urllib.request.urlretrieve('${GEOMETRY_MODEL_URL}', 'model_geometry.onnx')" \
    && echo "${GEOMETRY_MODEL_SHA256}  model_geometry.onnx" | sha256sum -c -

COPY segmentation.py geometry_model.py planes.py polygon.py folds.py maskops.py measure.py analysis.py main.py ./

# Geometry cost knobs (see README "Model geometrii"): shorter side of the geometry
# model's input and its ViT token budget. 512 / 1200 is the benchmarked combo;
# drop to 384 / 840 if Cloud Run timing needs it (user decision, see README).
ENV GEOMETRY_NUM_TOKENS=1200 GEOMETRY_INPUT_SIZE=512
# Reported by /health so a running revision can be traced back to the exact weights.
ENV GEOMETRY_MODEL_REVISION=e50ffda41565591092adea54c6ac83d6212e1e23

# Cloud Run injects $PORT (defaults to 8080).
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}"]
