"""Open the built studio in a real browser and check that it works.

Usage: python scripts/check_studio.py [url]
Needs the API and studio running, and `pip install playwright && playwright install chromium`.
"""

import json
import sys

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:3000"
# Each 3D label is an absolutely placed box. A library bug once left the first one empty.
LABELS = """() => [...document.querySelectorAll('div')]
  .filter(d => d.style.position === 'absolute' && /translate3d\\(.*px.*px/.test(d.style.transform))
  .map(d => d.textContent.trim())"""

with sync_playwright() as p:
    browser = p.chromium.launch(
        args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    )
    page = browser.new_page(viewport={"width": 1440, "height": 860})
    page.set_default_timeout(60_000)
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(URL)
    page.wait_for_selector("canvas")
    page.wait_for_function(f"() => ({LABELS})().filter(Boolean).length > 0")
    page.wait_for_timeout(3000)

    scenes = page.locator("select").first
    for scene in scenes.locator("option").evaluate_all("els => els.map(e => e.value)"):
        if scenes.input_value() != scene:
            with page.expect_response(lambda r, s=scene: r.url.endswith(f"/scenes/{s}/playback")) as reply:
                scenes.select_option(scene)
            assert reply.value.ok, scene
            page.wait_for_selector("canvas")
        page.wait_for_timeout(3000)
        labels = page.evaluate(LABELS)
        assert labels and all(labels), f"{scene}: empty label in {labels}"
        print(f"{scene}: {len(labels)} labels")

    page.get_by_label("Play", exact=True).click()
    page.wait_for_function("() => Number(document.querySelector('input[type=range]').value) > 5")
    page.get_by_label("Pause").click()

    with page.expect_response(
        lambda r: r.url.endswith("/simulate") and r.request.method == "POST"
    ) as replan:
        page.get_by_role("button", name="Quick Drop").click()
    assert replan.value.ok
    assert json.loads(replan.value.request.post_data)["obstacles"]
    page.wait_for_selector("text=/Closest it came|could not avoid/")
    page.wait_for_timeout(2000)
    print(page.get_by_role("status").first.inner_text())
    assert any(label.startswith("CF") for label in page.evaluate(LABELS)), "dropped hazard has no label"
    assert not errors, errors
    browser.close()
print("Studio OK")
