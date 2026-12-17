# Server image for Render (render.yaml) or a Hugging Face Docker Space (deploy/deploy_hf.py). Both serve it over
# HTTPS, which phones require for the camera and GPS.
# Build locally:  docker build -t roadwatch . && docker run -p 7860:7860 roadwatch
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

COPY --chown=user app app

# The ONNX models are not in git. Download the ones listed in MODELS that are missing from app/static/models.
# A build from a git clone (Render) gets the YOLOv8n-seg exports, which fit Render's free 0.1 CPU / 512 MB plan;
# a local build or the HF Space deploy uses the models already in app/static/models.
ARG MODEL_REPO=https://huggingface.co/atharvmitkari/roadwatch-models/resolve/main
ARG MODELS="y8n_640 y8n_480 y8n_416 y8n_320"
RUN python -c "import sys, pathlib, urllib.request as u; d = pathlib.Path('app/static/models'); \
d.mkdir(parents=True, exist_ok=True); \
[u.urlretrieve(f'{sys.argv[1]}/{m}.onnx', d / f'{m}.onnx') for m in sys.argv[2:] if not (d / f'{m}.onnx').exists()]" \
    "$MODEL_REPO" $MODELS \
    && ls -l app/static/models

USER user
EXPOSE 7860
# Render sets PORT (10000); Hugging Face Spaces use 7860.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips '*'"]
