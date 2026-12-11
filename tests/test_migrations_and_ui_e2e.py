"""
Alembic Migration Tests & Playwright Headless End-to-End UI Verification
for Aegis Research Lab.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import uvicorn
from playwright.sync_api import sync_playwright
from sqlalchemy import create_engine, inspect

from serving.server import create_research_app

REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_alembic_upgrade_downgrade_lifecycle(tmp_path: Path):
    db_file = tmp_path / "alembic_lifecycle.db"
    env = dict(os.environ)
    env["DATABASE_URL"] = f"sqlite:///{db_file}"

    up = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert up.returncode == 0, up.stderr

    eng = create_engine(env["DATABASE_URL"])
    tables = set(inspect(eng).get_table_names())
    expected = {
        "aegis_datasets",
        "aegis_experiments",
        "aegis_eval_runs",
        "aegis_worker_heartbeats",
        "aegis_regression_alerts",
        "aegis_calibration_samples",
        "aegis_audit_logs",
        "aegis_arena_battles",
    }
    assert expected.issubset(tables)

    down = subprocess.run([sys.executable, "-m", "alembic", "downgrade", "base"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert down.returncode == 0, down.stderr

    up2 = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
    assert up2.returncode == 0, up2.stderr


def test_playwright_research_observatory_all_10_screens(tmp_path: Path):
    port = _find_free_port()
    db_url = f"sqlite:///{tmp_path / 'ui_e2e.db'}"
    app = create_research_app(database_url=db_url, artifacts_dir=tmp_path / "art", start_worker=False)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)

    console_errors: list[str] = []
    page_errors: list[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
            page.wait_for_selector("#overview-kpis > div", timeout=5000)
            assert "Aegis Research Lab" in page.content()

            # Register a real experiment via the UI form on Screen 2
            page.click('button[data-screen="registry"]')
            page.wait_for_selector("#screen-registry.active")
            page.wait_for_function("document.querySelector('#exp-dataset')?.options.length > 0", timeout=5000)
            page.fill("#exp-name", "E2E Verified Experiment")
            page.fill("#exp-model", "sshleifer/tiny-gpt2")
            with page.expect_response(lambda r: "/api/v2/experiments" in r.url and r.request.method == "POST", timeout=10000) as resp_info:
                page.click('#form-register-exp button[type="submit"]')
            assert resp_info.value.status == 200, f"Experiment POST failed: {resp_info.value.status}"
            page.wait_for_function(
                "document.querySelector('#registry-list')?.innerText.includes('E2E Verified Experiment')",
                timeout=12000,
            )
            assert "E2E Verified Experiment" in page.locator("#registry-list").inner_text()

            # Navigate through all 10 screens and verify each becomes active cleanly
            screens = [
                "overview",
                "registry",
                "compare",
                "run-details",
                "regressions",
                "statistics",
                "datasets",
                "workers",
                "failures",
                "reports",
                "arena",
                "models",
            ]
            for sc in screens:
                page.click(f'button[data-screen="{sc}"]')
                assert page.locator(f"#screen-{sc}.active").count() == 1

            page.click('button[data-screen="models"]')
            page.wait_for_selector("#catalog-grid > div", timeout=5000)
            assert "claude-fable-5-2" in page.locator("#catalog-grid").inner_text()
            page.click('button[data-screen="overview"]')
            reports_dir = REPO_ROOT / "reports"
            reports_dir.mkdir(exist_ok=True)
            page.screenshot(path=str(reports_dir / "ui_observatory_e2e.png"), full_page=True)
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)

    assert not page_errors, f"Uncaught page errors: {page_errors}"
    assert not console_errors, f"Browser console errors: {console_errors}"
