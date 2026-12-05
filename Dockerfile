FROM python:3.13-slim

ARG TORCH_VERSION=2.11.0

# Hugging Face Spaces run containers as uid 1000; local Docker works the same way
RUN useradd -m -u 1000 user && mkdir -p /home/user/app && chown user:user /home/user/app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /home/user/app

# CPU-only PyTorch (same version as the training environment), then the remaining dependencies
RUN pip install --no-cache-dir torch==${TORCH_VERSION} --index-url https://download.pytorch.org/whl/cpu
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY --chown=user:user . .
USER user

# Bake the fine-tuned models, corpus and BGE embeddings into the image (from the Hugging Face Hub)
RUN python data/scripts/download_assets.py

# Everything is cached in the image: no network needed at runtime
ENV HF_HUB_OFFLINE=1

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
