from pathlib import Path
from streamlit.testing.v1 import AppTest

def test_streamlit_app_renders_cleanly_without_exceptions():
    app_path = str(Path(__file__).resolve().parents[1] / "app.py")
    at = AppTest.from_file(app_path, default_timeout=120)
    at.run()
    assert not at.exception, f"App raised exception: {at.exception}"
