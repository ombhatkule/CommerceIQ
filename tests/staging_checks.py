"""Run python tests/staging_checks.py PATH_TO_STAGED_APP from the repository."""
from pathlib import Path
import os
import subprocess
import sys
import time
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1] if "--isolated" not in sys.argv else Path.cwd()
sys.path.insert(0, str(ROOT))
import deploy


def check_service(env):
    process = subprocess.Popen([sys.executable, "-B", "deploy.py", "serve"], env=env)
    try:
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError("Staging server stopped before becoming healthy")
            try:
                deploy.health()
                print("Streamlit health passed", flush=True)
                return
            except (OSError, ValueError):
                time.sleep(1)
        raise TimeoutError("Staging health timed out")
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=20)


def check_assets():
    from src.data_loader import load_dashboard_data
    from src.model_performance import MODEL_INVENTORY
    from src.delivery_risk_prediction import load_delivery_models
    from src.sentiment_engine import predict_sentiment
    for model in MODEL_INVENTORY:
        for name in model["artifacts"]:
            if not (ROOT / name).is_file():
                raise RuntimeError(f"Incomplete model inventory: {name}")
    frames = load_dashboard_data()
    if len(frames) != 12 or len(load_delivery_models()) != 3:
        raise RuntimeError("Unexpected dashboard or model inventory")
    print("All dashboard tables and three saved pipelines loaded", flush=True)
    for text in ("Entrega rápida e produto excelente!", "The delivery was late."):
        prediction = predict_sentiment(text)
        if prediction.sentiment not in ("positive", "negative", "neutral"):
            raise RuntimeError("Invalid sentiment class")
    print("Local NLP inference passed in two languages", flush=True)


if __name__ == "__main__":
    if "--isolated" in sys.argv:
        check_service(os.environ)
        check_assets()
        sys.exit(0)
    if len(sys.argv) != 2:
        sys.exit("Supply the trusted directory created by deploy.py prepare --staging")
    stage = Path(sys.argv[1]).resolve()
    deploy.check(stage)
    if not (stage / "app.py").is_file() or stage == ROOT:
        sys.exit("Supply an isolated staged application.")
    # Use a disposable user home and no provider configuration.
    with TemporaryDirectory() as home:
        env = {k: os.environ[k] for k in ("SystemRoot", "PATH", "TEMP", "TMP", "WINDIR") if k in os.environ}
        env.update(HOME=home, USERPROFILE=home, HF_HOME=home, HF_HUB_OFFLINE="1",
                   HF_HUB_CACHE=str(stage / "hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                   HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                   COMMERCEIQ_BIND="127.0.0.1", PORT="18561", PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--isolated"],
                       env=env, cwd=stage, check=True)
