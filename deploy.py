"""Prepare verified runtime files and start CommerceIQ. Uses the standard library only."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
MODEL = "models--cardiffnlp--twitter-xlm-roberta-base-sentiment"
REVISION = "f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8"
WEIGHTS = {
    "config.json": "daeb7bd985217b249d89aaaa3fd589b3846e003d8d29d75fb78f0bd892609b41",
    "pytorch_model.bin": "93316a86051c359748c5d5453e7660c69a21a57cfb477892f95f539e3e171196",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "special_tokens_map.json": "7638f5bbbe86ef6d604ef28ad3647dc690d6d117c81c0d63e885416be8da1150",
}


def runtime_files():
    manifest = ROOT / "tests/artifacts.sha256"
    files = {}
    for line in manifest.read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ")
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.parts[0] not in {"data", "models"}:
            raise ValueError("Invalid artifact path in manifest")
        if name.startswith("data/cleaned/") and path.name not in {
            "order_payments_cleaned.csv", "sellers_cleaned.csv", "order_reviews_cleaned.csv"
        }:
            continue
        if path.name not in {"X_train.joblib", "y_train.joblib"}:
            files[path] = digest
    if len(files) != 24:
        raise ValueError("Unexpected artifact inventory. Review the runtime manifest.")
    return files


def verify(path, digest):
    if not path.is_file():
        raise ValueError(f"Missing runtime file: {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path.name}")


def check(root):
    files = runtime_files()
    for relative, digest in files.items():
        verify(root / relative, digest)
    hub = root / "hub" / MODEL
    ref = hub / "refs/main"
    if not ref.is_file() or ref.read_text(encoding="ascii") != REVISION:
        raise ValueError("Missing or incorrect offline sentiment model revision")
    for name, digest in WEIGHTS.items():
        verify(hub / "snapshots" / REVISION / name, digest)
    print(f"Verified {len(files)} application files and {len(WEIGHTS)} local NLP files.", flush=True)


def prepare(destination, cache):
    # Create a new private bundle only. Never merge into an existing release.
    if destination.exists():
        raise ValueError("Destination already exists. Choose a new release directory.")
    destination.mkdir(parents=True)
    for relative in runtime_files():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    relative = Path(MODEL) / "snapshots" / REVISION
    target = destination / "hub" / relative
    target.mkdir(parents=True)
    for name in WEIGHTS:
        shutil.copyfile(cache / relative / name, target / name)
    ref = destination / "hub" / MODEL / "refs/main"
    ref.parent.mkdir()
    ref.write_text(REVISION, encoding="ascii")
    check(destination)


def copy_staging_app(destination):
    """Mirror the public image inputs for a private, Docker-free staging run."""
    for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines():
        if not line.startswith("!") or line.endswith("/"):
            continue
        relative = Path(line[1:])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid source path")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    shutil.copyfile(ROOT / "tests/benchmark_pages.py", destination / "tests/benchmark_pages.py")
    with (destination / ".streamlit/config.toml").open("a", encoding="utf-8") as stream:
        stream.write("\n[secrets]\nfiles = []\n")


def port():
    value = int(os.getenv("PORT", "8501"))
    if not 1 <= value <= 65535:
        raise ValueError("PORT must be between 1 and 65535")
    return value


def health():
    url = f"http://127.0.0.1:{port()}/_stcore/health"
    with build_opener(ProxyHandler({})).open(url, timeout=4) as response:
        if response.status != 200 or response.read(32).strip() != b"ok":
            raise ValueError("Streamlit health check failed")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    stage = commands.add_parser("prepare")
    stage.add_argument("directory", type=Path)
    stage.add_argument("--hub", type=Path, default=Path.home() / ".cache/huggingface/hub")
    stage.add_argument("--staging", action="store_true", help="Include isolated application sources")
    validate = commands.add_parser("check")
    validate.add_argument("directory", nargs="?", type=Path, default=ROOT)
    commands.add_parser("health")
    commands.add_parser("serve")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.directory, args.hub)
        if args.staging:
            copy_staging_app(args.directory)
    elif args.action == "check":
        check(args.directory)
    elif args.action == "health":
        health()
    else:
        check(ROOT)
        os.chdir(ROOT)
        os.environ.update(HF_HUB_CACHE=str(ROOT / "hub"), HF_HUB_OFFLINE="1",
                          HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
        command = [sys.executable, "-m", "streamlit", "run", "app.py",
                   "--server.address=" + os.getenv("COMMERCEIQ_BIND", "127.0.0.1"),
                   f"--server.port={port()}", "--server.headless=true",
                   "--server.fileWatcherType=none", "--browser.gatherUsageStats=false",
                   "--client.showErrorDetails=none"]
        if os.name == "nt":
            from streamlit.web import cli
            sys.argv = command[2:]
            cli.main()
            return
        os.execv(sys.executable, command)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"Deployment check failed: {error}")
