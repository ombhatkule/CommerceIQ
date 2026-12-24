# CommerceIQ performance baseline

Run from the project root with the local datasets present.

```powershell
.\venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\venv\Scripts\python.exe -B tests/benchmark_pages.py
```

## Default-page timings

Local Streamlit AppTest, seconds per run. Each measurement covers one first visit and
one immediate repeat in the same session, in navigation order. Later pages can reuse
cached files. The benchmark disables secrets and mocks Groq. These observations
exclude browser rendering, live API calls, concurrent users and NLP startup.
Times vary by machine and system load.

| Page | First before | First after | Repeat before | Repeat after |
|---|---:|---:|---:|---:|
| Executive Overview | 7.663 | 4.017 | 6.576 | 1.145 |
| Sales Analytics | 16.984 | 2.375 | 15.848 | 2.106 |
| Customer Intelligence | 28.392 | 2.302 | 25.557 | 1.713 |
| Demand Forecasting | 0.816 | 0.192 | 0.970 | 0.157 |
| Delivery Risk Prediction | 7.588 | 0.968 | 1.654 | 0.878 |
| Customer Sentiment Analysis | 8.249 | 2.147 | 8.123 | 1.840 |
| Model Performance & Evaluation | 4.273 | 0.052 | 3.157 | 0.032 |
| AI Business Insights | 6.201 | 4.282 | 0.153 | 0.055 |

## What changed

- Load each table at first access and reuse it for that run. Streamlit caches independent copies across runs. File path, nanosecond modification time and size drive cache refresh. Clear caches after replacing files if both size and timestamp were preserved.
- Render expensive analytics on the selected tab. Opening a tab now incurs some work previously performed on initial page load. Several tab groups use fragments to avoid reprocessing filters. Interactive prediction widgets remain mounted.
- Use object-backed membership checks for high-cardinality identifiers. Sum repeated customer purchases with the original rounding and missing-value rules. Preserve the original product ranking operation to retain tie order.
- Load the chosen delivery pipeline when scoring or inspecting it. Comparative validation needs all three. Score at most 4,096 rows per model call. The uploaded CSV and exported result still occupy memory in full.
- Keep the local NLP resource cache. A separate offline CPU trial using existing local weights took 18.946 seconds initially and 0.064 and 0.056 seconds on repeat. The process reported a peak working set of about 1,032 MiB. Allow extra memory for the dashboard, concurrent sessions and model downloads.

## Verification and further work

All eight default pages and 23 additional top-level tab selections rendered in offline checks. The mocked chat returned a response. Original and optimized outputs matched exactly for the overview filters, full and filtered sales, customer summaries, lifetime spending and product rankings checked. Each saved delivery model matched unbatched probabilities within numerical tolerance and produced identical threshold decisions across 8,200 complete validation rows.

An in-memory Parquet round trip preserved the exact master orders, product sales and sentiment frames. Combined read time dropped from about 0.31 to 0.14 seconds on this machine. CSV remains the single runtime source because reads are cached and the measured gain was small compared with analytical work. Revisit storage formats with larger datasets. Benchmark concurrent sessions and browser interaction on the deployment host before setting capacity targets.
