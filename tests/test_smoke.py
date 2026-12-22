"""Smoke tests: the backend pipeline runs and the Streamlit wizard renders end to end.

Run from the repository root:  pytest -q
"""

import os

import pytest
from streamlit.testing.v1 import AppTest

from database import get_3tier_vault_metrics, init_db
from scraper import extract_product_info_from_html

APP_PATH = os.path.join(os.path.dirname(__file__), "..", "app.py")


@pytest.fixture(autouse=True)
def _run_in_repo_root(monkeypatch):
    # app.py uses repo-relative paths (models/, synthetic_purchases.csv, wishlist.db)
    monkeypatch.chdir(os.path.join(os.path.dirname(__file__), ".."))


def test_database_init(tmp_path):
    db = str(tmp_path / "test.db")
    init_db(db)
    metrics = get_3tier_vault_metrics(db)
    assert metrics["active_count"] == 0


def test_scraper_parses_mock_html():
    html = (
        '<html><head><title>Sony WH-1000XM5 Headphones</title></head>'
        '<body><span class="price">$399.99</span></body></html>'
    )
    info = extract_product_info_from_html(html)
    assert info["price"] == pytest.approx(399.99)


def test_app_renders_without_errors():
    at = AppTest.from_file(APP_PATH, default_timeout=300).run()
    assert not at.exception


@pytest.mark.parametrize("scenario", ["Scenario A", "Scenario B", "Scenario C"])
def test_wizard_reaches_verdict_step(scenario):
    at = AppTest.from_file(APP_PATH, default_timeout=300).run()
    next(b for b in at.button if scenario in b.label).click().run()

    # Step 1 -> Step 2 -> Step 3 via the "Proceed" buttons
    for _ in range(2):
        next(b for b in at.button if "➔" in b.label).click().run()
        assert not at.exception

    assert "Step 3" in at.session_state["current_step"]
