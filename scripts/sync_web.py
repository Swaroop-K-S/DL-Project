"""Sync the design artifacts into web/ (FastAPI) and docs/ (GitHub Pages).

Usage:  python3 scripts/sync_web.py <soundguard_artifact.html> <studio_artifact.html>

- web/soundguard.html, web/index.html  -> served by soundguard.server (theme tokens injected at runtime)
- docs/index.html, docs/studio.html    -> static GitHub Pages build (theme tokens, favicon, manifest baked in)
- docs/manifest.json, docs/sw.js       -> installable, offline-capable PWA
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB, DOCS = ROOT / "web", ROOT / "docs"

INTERNAL_TAILWIND = "https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"
PUBLIC_TAILWIND = "https://cdn.tailwindcss.com"

FAVICON = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
    "%3Crect width='32' height='32' rx='8' fill='%230b1120'/%3E"
    "%3Cpath d='M5 16h4l3-8 4 16 3-10 3 2h5' fill='none' stroke='%2338bdf8' stroke-width='2.6' "
    "stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E"
)

LINK_CLS = ("text-xs font-mono px-2 py-0.5 rounded-md border border-[var(--border)] "
            "bg-[var(--background)] text-[var(--link)] hover:underline")


def theme_block() -> str:
    """Re-use the exact dark + daylight tokens the FastAPI server injects."""
    src = (ROOT / "soundguard" / "server.py").read_text(encoding="utf-8")
    m = re.search(r'(<style id="standalone-theme-tokens">.*?</style>)', src, re.S)
    assert m, "theme tokens not found in server.py"
    return m.group(1)


def add_cross_link(html: str, kind: str) -> str:
    if "data-cross-link" in html:
        return html
    if kind == "soundguard":
        link = f'<a data-cross-link href="./studio.html" class="{LINK_CLS}">Open AegisNet Studio →</a>'
        anchor = '<h1 class="text-lg sm:text-xl font-bold tracking-tight">SoundGuard Zero</h1>'
    else:
        link = f'<a data-cross-link href="./index.html" class="{LINK_CLS}">← Back to SoundGuard Zero</a>'
        anchor = '<h1 class="text-lg sm:text-xl font-bold tracking-tight">AegisNet Forensics Studio</h1>'
    assert anchor in html, f"header anchor missing for {kind}"
    return html.replace(anchor, anchor + "\n          " + link, 1)


def to_static(html: str) -> str:
    html = html.replace(INTERNAL_TAILWIND, PUBLIC_TAILWIND)
    sw_reg = "" if "serviceWorker" in html else (
        "<script>if ('serviceWorker' in navigator) { window.addEventListener('load', () => "
        "navigator.serviceWorker.register('./sw.js').catch(() => {})); }</script>\n"
    )
    head = (
        f'<link rel="icon" href="{FAVICON}" />\n'
        '<link rel="manifest" href="./manifest.json" />\n'
        '<meta name="theme-color" content="#0b1120" />\n'
        + theme_block() + "\n" + sw_reg
    )
    return html.replace("</head>", head + "</head>", 1)


MANIFEST = {
    "name": "SoundGuard Zero — Acoustic Fault & Tamper Guard",
    "short_name": "SoundGuard",
    "description": "Zero-shot acoustic fault and covert-tamper detection with the AegisNet deep learning engine.",
    "start_url": "./index.html",
    "scope": "./",
    "display": "standalone",
    "background_color": "#0b1120",
    "theme_color": "#0b1120",
    "icons": [{"src": FAVICON.replace("%23", "%23"), "sizes": "any", "type": "image/svg+xml", "purpose": "any"}],
}

SW = """// SoundGuard Zero service worker: cache-first app shell, network-first for /api.
const CACHE = "sgz-shell-dev";
const SHELL = ["./", "./index.html", "./studio.html", "./manifest.json"];
self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.pathname.includes("/api/") || url.pathname.includes("/ws/")) return;
  e.respondWith(
    fetch(e.request)
      .then((res) => {
        if (res.ok && (url.origin === location.origin || url.hostname === "cdn.tailwindcss.com")) {
          const copy = res.clone();
          caches.open(CACHE).then((c) => c.put(e.request, copy));
        }
        return res;
      })
      .catch(() => caches.match(e.request).then((m) => m || caches.match("./index.html")))
  );
});
"""


def main() -> None:
    sg_src, studio_src = Path(sys.argv[1]), Path(sys.argv[2])
    sg = add_cross_link(sg_src.read_text(encoding="utf-8"), "soundguard")
    st = add_cross_link(studio_src.read_text(encoding="utf-8"), "studio")
    WEB.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    (WEB / "soundguard.html").write_text(sg, encoding="utf-8")
    (WEB / "index.html").write_text(st, encoding="utf-8")
    (DOCS / "index.html").write_text(to_static(sg), encoding="utf-8")
    (DOCS / "studio.html").write_text(to_static(st), encoding="utf-8")
    for d in (WEB, DOCS):
        (d / "manifest.json").write_text(json.dumps(MANIFEST, indent=2, ensure_ascii=False), encoding="utf-8")
        (d / "sw.js").write_text(SW, encoding="utf-8")
    (DOCS / ".nojekyll").touch()
    print("synced web/ and docs/")


if __name__ == "__main__":
    main()
