from __future__ import annotations

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_legal_notice_removed():
    html = (_REPO_ROOT / "frontend" / "index.html").read_text("utf-8")
    js = (_REPO_ROOT / "frontend" / "app.js").read_text("utf-8")

    removed_sentence = (
        "is an independent community project, not an official Google product. "
        "For personal, interactive use only — do not sell or share access."
    )
    assert 'id="page-dashboard"' in html
    dashboard_section = html.split('id="page-dashboard"', 1)[1].split("</section>", 1)[0]
    assert removed_sentence not in dashboard_section
    assert "independentNotice" not in dashboard_section
    assert "independentNotice" not in js


def test_copy_logs_button_and_handler_present():
    html = (_REPO_ROOT / "frontend" / "index.html").read_text("utf-8")
    js = (_REPO_ROOT / "frontend" / "app.js").read_text("utf-8")

    assert 'id="copy-logs"' in html
    assert 'id="clear-logs"' in html
    copy_idx = html.index('id="copy-logs"')
    clear_idx = html.index('id="clear-logs"')
    assert abs(copy_idx - clear_idx) < 300

    assert "copy-logs" in js
    assert "clipboard.writeText" in js
    assert "notify(" in js
    assert "logsCopied" in js
    assert "logsCopyFailed" in js
