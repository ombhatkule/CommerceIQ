from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import cloud_release as release


class DeploymentChecksCloud(TestCase):
    def test_verified_download(self):
        path = Path("data/processed/example.csv")
        files = {path: sha256(b"valid").hexdigest()}
        for mode in ("valid", "damaged", "extra"):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                payload = BytesIO()
                with ZipFile(payload, "w") as archive:
                    archive.writestr(path.as_posix(), b"damaged" if mode == "damaged" else b"valid")
                    if mode == "extra":
                        archive.writestr("../unsafe", "bad")
                payload.seek(0)
                with patch.object(release.deploy, "runtime_files", return_value=files), \
                        patch.object(release, "build_opener") as build:
                    build.return_value.open.return_value = payload
                    if mode == "valid":
                        release.download("https://storage.invalid/test", Path(folder))
                        self.assertEqual((Path(folder) / path).read_bytes(), b"valid")
                    else:
                        with self.assertRaises(ValueError):
                            release.download("https://storage.invalid/test", Path(folder))

    def test_no_insecure_download_or_url_in_error(self):
        with patch.object(release, "build_opener") as build:
            with self.assertRaises(ValueError) as error:
                release.private_runtime("http://storage.invalid/test?sample=hidden")
            build.assert_not_called()
            self.assertNotIn("hidden", str(error.exception))
            build.return_value.open.side_effect = OSError("hidden")
            with self.assertRaises(ValueError) as error:
                release.private_runtime("https://storage.invalid/test")
            self.assertNotIn("hidden", str(error.exception))
