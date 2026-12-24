"""
Smoke tests verifying dashboard integrity and zero dynamic Plotly JS CDN imports (100% Milestone).
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_dashboard_has_no_plotly_imports():
    app_src = (PROJECT_ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
    assert "import plotly" not in app_src
    assert "st.plotly_chart" not in app_src
    assert "name2" not in app_src or "format_facility_label" in app_src
    assert "name2" not in app_src
    # Confirm native charts & all 7 views exist
    assert "st.line_chart" in app_src
    assert "st.bar_chart" in app_src
    assert "st.map" in app_src
    for view_label in [
        "Hospital Inventory",
        "Prescriptive Rebalancing",
        "Stress-Test Simulator",
        "Alert Center",
        "Model Tournament & Thresholds",
        "Probability Calibration",
        "Methodology & API Docs",
    ]:
        assert view_label in app_src, f"Missing dashboard view: {view_label}"


def test_dashboard_compiles_cleanly():
    app_path = PROJECT_ROOT / "dashboard" / "app.py"
    source = app_path.read_text(encoding="utf-8")
    compile(source, str(app_path), "exec")
