"""Run from the project root with Python 3.11. Requires the local dataset snapshot."""
from contextlib import chdir
from pathlib import Path
import sys
import tomllib
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    with TemporaryDirectory() as temporary, chdir(temporary):
        # Isolate Streamlit configuration before importing the application.
        config = Path(".streamlit")
        config.mkdir()
        theme = (root / config / "config.toml").read_text(encoding="utf-8")
        settings = tomllib.loads(theme)
        if "secrets" not in settings:
            theme += "\n[secrets]\nfiles = []\n"
        elif settings["secrets"].get("files") != []:
            raise ValueError("Benchmark requires disabled Streamlit secret files.")
        theme += "\n[browser]\ngatherUsageStats = false\n"
        tomllib.loads(theme)
        (config / "config.toml").write_text(theme, encoding="utf-8")
        from streamlit.testing.v1 import AppTest
        from src.workspace import NAVIGATION
        from src import ai_business_insights as assistant

        with patch.object(assistant, "groq_configuration", return_value=(None, None)), \
                patch.object(assistant, "generate_qualitative_context", return_value=(None, "Offline")):
            app = AppTest.from_file(str(root / "app.py"), default_timeout=180)
            for index, page in enumerate(NAVIGATION):
                if index:
                    app.radio(key="workspace_page").set_value(page)
                for visit in ("first", "repeat"):
                    start = perf_counter()
                    app.run()
                    duration = perf_counter() - start
                    if app.exception or app.error:
                        raise RuntimeError(f"{page} failed during {visit} visit")
                    print(f"{page} | {visit} | {duration:.3f}s | {len(app.get('plotly_chart'))} charts", flush=True)


if __name__ == "__main__":
    main()
