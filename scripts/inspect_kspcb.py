"""Live discovery of the KSPCB air-quality page.

Fetches https://kspcb.karnataka.gov.in/environmental-monitoring/air with httpx, then
renders it in headless Chromium (Playwright, reusing /usr/bin/chromium) while capturing
every network request. Writes raw artefacts + a JSON report to data/cache/kspcb_inspect/.

Usage: .venv/bin/python scripts/inspect_kspcb.py [--url URL] [--no-browser]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "cache" / "kspcb_inspect"
DEFAULT_URL = "https://kspcb.karnataka.gov.in/environmental-monitoring/air"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"
KEYWORDS = re.compile(r"air|aqi|caaqms|ambient|monitor|quality|pm\s*2\.?5|pm10|station|bengaluru|bangalore|naqi|cpcb", re.I)


def analyse_html(html: str, base: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = urljoin(base, a["href"])
        text = " ".join(a.get_text(" ", strip=True).split())[:140]
        links.append({"text": text, "href": href})
    rel = [link for link in links if KEYWORDS.search(link["text"] + " " + link["href"])]
    docs = [link for link in links if re.search(r"\.(pdf|xlsx?|csv|docx?)(\?|$)", link["href"], re.I)]
    iframes = [urljoin(base, f.get("src", "")) for f in soup.find_all("iframe")]
    scripts = [urljoin(base, s["src"]) for s in soup.find_all("script", src=True)]
    tables = []
    for t in soup.find_all("table"):
        rows = [[" ".join(c.get_text(" ", strip=True).split()) for c in tr.find_all(["th", "td"])] for tr in t.find_all("tr")]
        tables.append({"n_rows": len(rows), "head": rows[:6]})
    title = soup.title.get_text(strip=True) if soup.title else ""
    main = soup.find("main") or soup.body or soup
    text = " ".join(main.get_text(" ", strip=True).split())
    snippets = sorted({m.group(0) for m in re.finditer(r".{0,80}(AQI|CAAQMS|PM2\.5|PM10|Ambient Air).{0,80}", text, re.I)})[:30]
    return {
        "title": title, "n_links": len(links), "relevant_links": rel[:120], "document_links": docs[:120],
        "iframes": iframes, "scripts": scripts[:60], "tables": tables, "text_snippets": snippets,
        "text_len": len(text),
    }


def fetch_httpx(url: str) -> dict:
    rep: dict = {"url": url}
    t0 = time.perf_counter()
    for verify in (True, False):
        try:
            with httpx.Client(timeout=30, follow_redirects=True, verify=verify, headers={"User-Agent": UA}) as c:
                r = c.get(url)
            rep.update({
                "tls_verified": verify, "status": r.status_code, "final_url": str(r.url),
                "content_type": r.headers.get("content-type"), "bytes": len(r.content),
                "server": r.headers.get("server"), "elapsed_s": round(time.perf_counter() - t0, 2),
                "redirect_chain": [str(h.url) for h in r.history],
            })
            (OUT / "httpx_page.html").write_text(r.text, encoding="utf-8", errors="replace")
            if "html" in (r.headers.get("content-type") or ""):
                rep["analysis"] = analyse_html(r.text, str(r.url))
            return rep
        except httpx.HTTPError as exc:
            rep.setdefault("errors", []).append(f"verify={verify}: {type(exc).__name__}: {exc}")
    return rep


async def fetch_browser(url: str) -> dict:
    from playwright.async_api import async_playwright

    exe = shutil.which("chromium") or "/usr/bin/chromium"
    rep: dict = {"url": url, "chromium": exe, "requests": []}
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=exe, headless=True, args=["--no-sandbox"])
        ctx = await browser.new_context(user_agent=UA, ignore_https_errors=True)
        page = await ctx.new_page()

        def on_response(resp):
            req = resp.request
            rep["requests"].append({
                "url": resp.url, "method": req.method, "status": resp.status,
                "resource_type": req.resource_type, "content_type": resp.headers.get("content-type", ""),
            })

        page.on("response", on_response)
        try:
            resp = await page.goto(url, wait_until="networkidle", timeout=60000)
            rep["status"] = resp.status if resp else None
        except Exception as exc:  # noqa: BLE001
            rep["goto_error"] = f"{type(exc).__name__}: {exc}"
        await page.wait_for_timeout(3000)
        html = await page.content()
        (OUT / "rendered_page.html").write_text(html, encoding="utf-8")
        await page.screenshot(path=str(OUT / "rendered_page.png"), full_page=True)
        rep["final_url"] = page.url
        rep["analysis"] = analyse_html(html, page.url)
        rep["frames"] = [f.url for f in page.frames]
        # Capture JSON/XHR bodies (small ones) for inspection
        xhr = [r for r in rep["requests"] if r["resource_type"] in ("xhr", "fetch")]
        rep["xhr_fetch"] = xhr
        rep["json_responses"] = [r for r in rep["requests"] if "json" in r["content_type"]]
        await browser.close()
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "target": a.url}
    print(f"[httpx] GET {a.url}")
    report["httpx"] = fetch_httpx(a.url)
    h = report["httpx"]
    print(f"  status={h.get('status')} type={h.get('content_type')} bytes={h.get('bytes')} errors={h.get('errors')}")
    if not a.no_browser:
        print("[playwright] rendering with headless chromium + network capture")
        try:
            report["browser"] = asyncio.run(fetch_browser(a.url))
            b = report["browser"]
            print(f"  status={b.get('status')} requests={len(b['requests'])} xhr/fetch={len(b.get('xhr_fetch', []))} frames={len(b.get('frames', []))}")
        except Exception as exc:  # noqa: BLE001
            report["browser"] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"  browser failed: {exc}")
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report → {OUT / 'report.json'}")
    for src in ("httpx", "browser"):
        an = (report.get(src) or {}).get("analysis") or {}
        if an:
            print(f"\n== {src}: title={an['title']!r} links={an['n_links']} tables={len(an['tables'])} iframes={an['iframes']}")
            for link in an["relevant_links"][:40]:
                print(f"   - {link['text'][:70]!r:72s} {link['href']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
