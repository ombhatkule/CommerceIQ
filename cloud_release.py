"""Build and restore the private Streamlit release without publishing raw data."""
from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler
from zipfile import ZipFile, ZIP_DEFLATED

import deploy

LIMIT = 200 * 1024 * 1024
REPORT = Path("reports/delivery_delay_model_evaluation.md")


def package():
    files = deploy.runtime_files()
    for path, digest in files.items():
        deploy.verify(deploy.ROOT / path, digest)
    folder = deploy.ROOT / ".cache"
    folder.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, prefix="CommerceIQ-private-", suffix=".zip",
                                     delete=False) as output:
        with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=3) as archive:
            for path in files:
                archive.write(deploy.ROOT / path, path.as_posix())
    print(output.name)


def restore(source, root):
    files = deploy.runtime_files()
    with ZipFile(source) as archive:
        names = archive.namelist()
        if len(names) != len(files) or set(names) != {p.as_posix() for p in files}:
            raise ValueError("Unexpected release inventory")
        if sum(entry.file_size for entry in archive.infolist()) > LIMIT:
            raise ValueError("Release too large")
        for path, digest in files.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(path.as_posix()) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            deploy.verify(target, digest)
    (root / REPORT).parent.mkdir(exist_ok=True)
    shutil.copyfile(deploy.ROOT / REPORT, root / REPORT)


class DirectOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Use a direct storage URL")


def download(url, root):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username is not None:
        raise ValueError("HTTPS required")
    with tempfile.TemporaryFile() as file:
        with build_opener(DirectOnly()).open(url, timeout=60) as response:
            while block := response.read(1024 * 1024):
                if file.tell() + len(block) > LIMIT:
                    raise ValueError("Download too large")
                file.write(block)
        file.seek(0)
        restore(file, root)


def private_runtime(url=None, *, hf=None):
    directory = tempfile.TemporaryDirectory(prefix="commerceiq-")
    try:
        root = Path(directory.name)
        if hf:
            from huggingface_hub import hf_hub_download

            repo, filename, token = hf
            archive = Path(hf_hub_download(
                repo_id=repo, repo_type="dataset", filename=filename, token=token,
                cache_dir=str(root / "download"), endpoint="https://huggingface.co",
            ))
            if archive.stat().st_size > LIMIT:
                raise ValueError("Download too large")
            restore(archive, root)
        else:
            download(url, root)
    except Exception:
        directory.cleanup()
        if hf:
            raise ValueError("Private dataset unavailable. Check Hugging Face read access, "
                             "repository ID, ZIP filename and release checksums.") from None
        # Provider exceptions may include a signed URL. Never display them.
        raise ValueError("Private release unavailable. Check the direct download URL, "
                         "expiry and release checksums.") from None
    return directory


if __name__ == "__main__":
    package()
