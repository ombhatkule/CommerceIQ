# CommerceIQ baseline

Use Python 3.11. The original application and dependency snapshot are in commit
`15a67ce`. The application reads prepared files from the project root. Keep a
separate private backup of data, models and notebooks. Git excludes them and
cannot recover them. The SHA-256 manifest detects changes to cleaned and
processed files and delivery pipelines. It contains no dataset rows or weights.

## Run offline checks

From the project root in PowerShell with the existing environment, run

```powershell
.\venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

On a checkout without local artifacts, run the synthetic subset with

```powershell
python -B -m unittest discover -s tests -k OfflineLogic -v
```

The full suite expects the local snapshot listed in `tests/artifacts.sha256`.
Restore the same paths from trusted storage. Review any data refresh against
the previous snapshot before updating either expected values or hashes.
Streamlit may warn that no runtime is active during test discovery. These tests
do not launch a server, load pipeline objects, download NLP weights or call Groq.

## Rebuild separately

Use a new environment to preserve the working one. Install the runtime with
`python -m pip install -r requirements.txt` or use `requirements-training.txt`
for additional notebook and database tools. Run `python -m pip check` and the
tests in that environment. The files pin direct dependencies for the local
Python 3.11 setup. Transitive packages and platform-specific wheels must be
verified on the deployment host. The tests use the standard library unittest
framework and require no separate test packages.
