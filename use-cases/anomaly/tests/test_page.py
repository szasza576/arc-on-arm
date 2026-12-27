"""The web page in a headless browser. It needs Playwright and a Chromium, else it is skipped."""

import os
import shutil

import pytest

from test_app import running_app  # noqa: F401, the fixture

sync_api = pytest.importorskip("playwright.sync_api")
CHROMIUM = os.getenv("CHROMIUM") or shutil.which("chromium")


@pytest.mark.skipif(not CHROMIUM, reason="no Chromium")
def test_the_buttons_of_the_page(running_app):  # noqa: F811
    url, belt, _ = running_app
    expect = sync_api.expect
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=CHROMIUM)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda message: message.type == "error" and errors.append(message.text))
        page.route("http://127.0.0.1:8889/**", lambda route: route.fulfill(body="video"))  # no MediaMTX here
        page.goto(url)
        expect(page.locator("#video")).to_have_attribute("src", "http://127.0.0.1:8889/video")
        expect(page.locator("#defects")).to_have_text("3", timeout=10_000)
        expect(page.locator("#speed")).to_have_value("30")
        page.click("#reset")
        expect(page.locator("#defects")).to_have_text("0")
        page.fill("#speed", "-40")
        page.click("#start")
        expect(page.locator("#state")).to_have_text("running")
        page.click("#stop")
        expect(page.locator("#state")).to_have_text("stopped")
        assert belt.motors.calls == [("start", -40, 40), ("stop",)]
        assert errors == []
        browser.close()
