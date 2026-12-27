"""One-command WhisperMacro self-healing showcase (CWD-independent)."""

from __future__ import annotations

import argparse
import difflib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from whispermacro.healer import SelectorHealer  # noqa: E402
from whispermacro.hud import NullHud, StatusHud  # noqa: E402
from whispermacro.runtime import MacroRuntime, load_and_run_macro  # noqa: E402

PORTAL_V1 = REPO_ROOT / "tests" / "fixtures" / "mock_portal_v1.html"
PORTAL_V2 = REPO_ROOT / "tests" / "fixtures" / "mock_portal_v2.html"


def _make_mock_healer() -> SelectorHealer:
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_data = json.loads(body["messages"][-1]["content"])
        dom = user_data["visible_elements"]
        match = next(
            (el for el in dom if el.get("data_testid") == "confirm-order-cta"),
            None,
        )
        if match is None:
            return httpx.Response(200, json={"message": {"content": "{}"}})
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps({"selector": match["selector_candidates"][0]})
                }
            },
        )

    return SelectorHealer(transport=httpx.MockTransport(_handler))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the WhisperMacro v1 -> broken v2 (self-heal) -> v2 (0-token replay) demo."
    )
    parser.add_argument("--headless", action="store_true", help="Run Chromium headlessly.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live local Ollama (qwen3:4b) instead of the deterministic mock healer.",
    )
    args = parser.parse_args(argv)

    hud = NullHud() if args.headless else StatusHud(title="WhisperMacro Demo")
    hud.start()
    results: list[tuple[str, Any]] = []

    try:
        with tempfile.TemporaryDirectory(prefix="wm_demo_") as tmp:
            tmp_dir = Path(tmp)
            portal_html = tmp_dir / "portal.html"
            portal_url = portal_html.resolve().as_uri()
            macro_path = tmp_dir / "demo_order.py"

            initial_macro = (
                "from whispermacro.runtime import MacroRuntime\n\n"
                "def run_macro(wm: MacroRuntime) -> None:\n"
                f"    wm.navigate(url={portal_url!r}, step_id='step_1')\n"
                "    wm.fill(selector='[data-testid=\"name-input\"]', value='Saravana', "
                "intent='enter customer name', step_id='step_2')\n"
                "    wm.click(selector='[data-testid=\"submit-btn\"]', "
                "intent='submit order', step_id='step_3')\n"
            )
            macro_path.write_text(initial_macro, encoding="utf-8")
            healer = SelectorHealer() if args.live else _make_mock_healer()
            mode_label = "live qwen3:4b" if args.live else "mock healer"
            print(f"WhisperMacro Demo ({mode_label})", flush=True)

            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=args.headless)
                try:
                    # Run 1: v1 happy path (0 LLM calls)
                    print("[1/3] Running macro against mock_portal_v1.html...", flush=True)
                    shutil.copyfile(PORTAL_V1, portal_html)
                    p1 = browser.new_page()
                    with MacroRuntime(
                        p1, macro_path=macro_path, healer=healer, hud=hud, timeout_ms=3000
                    ) as wm1:
                        s1 = load_and_run_macro(macro_path, wm1)
                    p1.close()
                    results.append(("Run 1 (v1)", s1))

                    # Run 2: v2 broken button -> self-heal + AST patch
                    print("[2/3] Overwriting with mock_portal_v2.html (self-healing)...", flush=True)
                    shutil.copyfile(PORTAL_V2, portal_html)
                    p2 = browser.new_page()
                    with MacroRuntime(
                        p2, macro_path=macro_path, healer=healer, hud=hud, timeout_ms=3000
                    ) as wm2:
                        s2 = load_and_run_macro(macro_path, wm2)
                    p2.close()
                    results.append(("Run 2 (v2 heal)", s2))

                    # Run 3: v2 rerun -> 0 LLM calls
                    print("[3/3] Re-running patched macro against mock_portal_v2.html...", flush=True)
                    p3 = browser.new_page()
                    with MacroRuntime(
                        p3, macro_path=macro_path, healer=healer, hud=hud, timeout_ms=3000
                    ) as wm3:
                        s3 = load_and_run_macro(macro_path, wm3)
                    p3.close()
                    results.append(("Run 3 (v2 rerun)", s3))
                finally:
                    browser.close()

            patched_macro = macro_path.read_text(encoding="utf-8")
            print("\nRun Summary")
            print(f"{'Run':<20} {'Steps':>5} {'Healed':>6} {'LLM':>4} {'MCP':>4} {'Time (ms)':>10}")
            print("-" * 55)
            for label, st in results:
                print(
                    f"{label:<20} {st.steps_executed:>5} {st.healed_steps:>6} "
                    f"{st.llm_calls:>4} {st.mcp_calls:>4} {st.duration_ms:>10.1f}"
                )

            diff = "".join(
                difflib.unified_diff(
                    initial_macro.splitlines(keepends=True),
                    patched_macro.splitlines(keepends=True),
                    fromfile="demo_order.py (before)",
                    tofile="demo_order.py (after)",
                )
            )
            print("\nAST Patch Diff:\n" + diff)
    finally:
        hud.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
