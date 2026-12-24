# Deploy CommerceIQ

CommerceIQ runs as one Streamlit service. The runtime uses prepared tables and saved artifacts. MySQL, training notebooks and a GPU are unnecessary for this release. Local staging binds to loopback and leaves Groq optional.

## Streamlit Community Cloud

Use Python 3.11 and app.py. Run `python cloud_release.py` locally to create a new
private ZIP under .cache. It includes all 24 verified runtime files, including
customer reviews and saved pipelines. Keep it out of Git and public file shares.
Review what visitors can see and download before enabling public access.

### Private Hugging Face dataset

Upload the ZIP to the root of a private dataset on the main branch. Create a
fine-grained token with read access only to that dataset. In the hosted app's
Settings → Secrets, add these top-level entries above any section headings.
Use the exact uploaded filename and owner. Keep the token out of Git.

```toml
HF_REPO_ID = "Ombhatkule/commerceiq-data"
HF_BUNDLE_FILE = "CommerceIQ-private-w_qat5zu.zip"
HF_TOKEN = "replace-in-Streamlit-only"
```

Save and reboot. This option takes priority when either dataset setting is present.
The app verifies the same 24 files as the direct URL option. Reboot after replacing
the ZIP. Test every page and check live inference separately.

### Alternative signed URL

Upload the ZIP to private object storage and create a read-only signed HTTPS
GET URL for that object. The URL must return the ZIP directly without redirects,
cookies or login pages. Add this top-level entry above any sections in the
hosted app's Settings → Secrets, preserving existing entries.

```toml
COMMERCEIQ_BUNDLE_URL = "replace-with-private-signed-URL"
```

Save and reboot. Renew the URL before expiry and reboot after changing it.
Cold starts require a valid URL. When the local orders file is absent the app
downloads once per resource cache, checks the inventory and SHA-256 hashes,
and uses a temporary directory. A checksum mismatch requires a matching bundle
and source revision. Local runs with the orders file keep using the project folder.

Open all eight pages after a cold start. Test live NLP separately on a host
with enough memory for the existing model. The ZIP excludes Hugging Face
weights, so first inference requires network access or an existing model cache.
Groq remains optional. Confirm provider quotas and access controls before
sharing the app publicly.

## Prepare the private bundle

Use Python 3.11 from a trusted working copy with the original data, models and local Hugging Face cache. From the repository root in PowerShell, run the following once for a new release.

```powershell
python -B deploy.py prepare .cache/phase5/stage --staging
python -B deploy.py check .cache/phase5/stage
```

If the destination already exists, use the check command alone. For updated sources or artifacts use a new directory and update the paths below. The staging copy is a snapshot. Editing the repository does not update it. Preparation refuses to overwrite an existing directory. A failed copy may leave a partial directory.

The bundle contains 24 runtime files under `data` and `models` plus four files from the cached `cardiffnlp/twitter-xlm-roberta-base-sentiment` revision `f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8`. Supply `--hub PATH` to select another trusted Hugging Face hub cache. Preparation copies only the listed files. The hub reference is created locally. SHA-256 verification runs before starting Streamlit. A different dataset or NLP release needs reviewed checksums and regression results.

Keep these directories private. A Git checkout or the container image alone cannot reproduce the dashboard. Restore approved artifacts from private storage and review rights to display review text and redistribute model weights before opening a public demo. Only use trusted Joblib files. Never bypass a hash mismatch by regenerating the manifest automatically.

## Test locally without Docker

For an existing staging environment, set `$runtime` to its Python executable. On a new machine, use a short environment path to avoid Windows filename limits when unpacking PyTorch. These PowerShell commands keep the virtual environment outside the repository.

```powershell
$venvPath = Join-Path $HOME "ciq311"
python -m venv $venvPath
$runtime = Join-Path $venvPath "Scripts\python.exe"
& $runtime -m pip install -r requirements-windows.lock
& $runtime -m pip check
```

The Windows x86-64 lock records the resolved runtime versions. It is a package version snapshot without wheel hashes. Linux builds use the direct requirements and a CPU-specific PyTorch wheel.

For this workspace’s original staging path, use `$runtime = ".\.cache\phase5\clean\Scripts\python.exe"`. Run the staged checks from the project root. The smoke test starts a temporary loopback server on port 18561, checks health, stops the server and verifies model loading and offline inference. It uses an isolated environment without provider credentials.

```powershell
& $runtime -B tests/staging_checks.py .cache/phase5/stage
& $runtime -B .cache/phase5/stage/deploy.py serve
```

Open [the local dashboard](http://127.0.0.1:8501). Stop with Ctrl+C. Set `PORT` to override 8501. The staged configuration disables Streamlit secret files. For the regular development dashboard keep using `streamlit run app.py`.

## Test the Linux image

Use a Linux x86-64 host with Docker and Compose. Start with 2 CPUs and 4â€“8 GiB of RAM for a small staging trial, then measure peak memory and concurrency there. The private paths must be readable by container UID 10001. Mount the directories read-only. The server will not start without a verified bundle.

```powershell
docker compose config --quiet
docker compose build --pull
docker compose run --rm --no-deps commerceiq python deploy.py check
docker compose up -d --wait
docker compose ps
docker compose exec commerceiq python deploy.py health
```

Compose defaults to `.cache/phase5/stage`. Set `COMMERCEIQ_BUNDLE` to an absolute path to use a different private release. If preparing assets for Compose alone, omit `--staging`. The image includes the source and report. Compose mounts only the three private directories.

The manual **Linux container check** in GitHub Actions builds the image, checks imports and validates refusal to run without assets. It does not push the image, start a public service or use private files. Download its `installed-linux` artifact to review resolved dependencies. For a release, retain the tested image by digest together with the matching bundle and configuration. Direct versions are pinned in `requirements.txt`. Rebuilding against new package indexes or a newer base image can change transitive dependencies.

## Host privately first

Use a Linux VM or container host with persistent private mounts, HTTPS, WebSocket support and an access-controlled reverse proxy. Start with a single replica. Keep the published Compose port on loopback. For another platform, mount the bundle at `/app/data`, `/app/models` and `/app/hub`. The container listens internally on `0.0.0.0` and honors `PORT`.

By default the dashboard answers supported questions locally. To enable optional commentary, inject `GROQ_API_KEY` through the host's secret manager at runtime. `GROQ_MODEL` is optional. The local Compose file deliberately omits both. Never put a key in build arguments, the image, repository, logs or screenshots. The NLP cache is read-only and offline. Network access to Groq is needed only for optional external commentary.

Check `/_stcore/health` for HTTP 200. This endpoint indicates server availability. Separately exercise all eight pages, filtered analytics, delivery scoring, live NLP and a permitted Groq request. Check [the quality runbook](reports/quality-checks.md) for offline tests. Monitor latency, memory, restarts and provider errors without logging prompts, reviews or uploaded records. Confirm access controls and concurrent-session behavior before changing visibility.

## Stop and roll back

Use `docker compose logs --tail 60 commerceiq` for startup diagnostics. Stop with `docker compose down`. If a release fails, restore the previous tested image digest and matching read-only bundle together, start the service again and repeat health and page checks. Preserve the previous bundle until the new release is verified.
