FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 \
    COMMERCEIQ_BIND=0.0.0.0 PORT=8501 \
    HOME=/home/commerceiq HF_HOME=/tmp/huggingface \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin commerceiq

COPY requirements.txt ./
# Use only the CPU wheel for PyTorch. Resolve its dependencies from PyPI.
RUN python -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu \
        "$(grep '^torch==' requirements.txt | tr -d '\r')+cpu" \
    && python -m pip install --only-binary=:all: -r requirements.txt \
    && python -m pip check \
    && python -m pip freeze > /app/installed-linux.txt

COPY app.py deploy.py ./
COPY src/ ./src/
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY tests/artifacts.sha256 ./tests/artifacts.sha256
COPY reports/delivery_delay_model_evaluation.md ./reports/delivery_delay_model_evaluation.md
USER 10001:10001
RUN python -c "import torch, transformers, xgboost, sklearn, streamlit, src.workspace; assert torch.version.cuda is None"
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=8s --start-period=90s --retries=3 CMD ["python", "deploy.py", "health"]
CMD ["python", "deploy.py", "serve"]
