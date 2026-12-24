# CommerceIQ quality checks

Use Python 3.11 from the project root. The commands below use the existing Windows virtual environment.

## Checks available from a source-only checkout

```powershell
.\venv\Scripts\python.exe -B -m unittest discover -s tests -v -k OfflineLogic -k PerformanceContracts -k test_reliability -k DeploymentChecks
```

The 34 synthetic checks run without local business data, model files, downloads or Groq credentials. The GitHub Actions workflow runs this selection and checks Python syntax on pushes and pull requests. Installing its Python dependencies requires package registry access. The workflow has only been tested locally at the test-command level.

## Full local validation

```powershell
.\venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\venv\Scripts\python.exe -B tests/ui_checks.py
```

Use the trusted local snapshot described in `tests/artifacts.sha256`. Keep the artifacts out of the public repository. Run the two commands sequentially to limit peak memory use.

- The first command passed 41 tests, including the synthetic checks. It verifies artifact fingerprints and compares all three saved pipelines against their unbatched predictions on 8,200 complete validation rows. It leaves the held-out test cohort out of prediction comparisons.
- The second command passed six Streamlit AppTest scenarios. It covers eight pages, 23 alternate tab selections, single-order scoring, missing-data isolation, NLP failure and recovery, conversation clearing and session isolation. It disables Streamlit secret files, mocks provider calls and blocks outgoing Requests traffic. Alternate tabs are selected through their initial state because this AppTest version lacks a tab click method.
- The isolated Edge preview used 1,440, 850 and 390 pixel viewports. It exercised the Sales Analytics tab switch and checked layouts separately from the AppTest suite.

## Reliability changes

Missing-file and schema diagnostics for dashboard and review tables now identify files by name. Invalid forecast values fail validation. The scoring code checks output dimensions, finite probabilities, bounds and row totals before applying thresholds. Missing or unreadable delivery models produce a short recovery message.

## Remaining release checks

Verify the hosted workflow, clean installation, licensed artifact provisioning, live provider connectivity, concurrent sessions and accessibility with assistive technology before public deployment. The suite has no measured coverage percentage. Local test success does not establish delivery model suitability for automated decisions.
