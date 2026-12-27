"""Rebuild the offline reading copy using only the figures and text in this checkout."""
import base64
import json
import re
from html import escape
from pathlib import Path
from urllib.parse import unquote

import matplotlib
import numpy as np
from markdown_it import MarkdownIt
from PIL import Image

from preview import make_previews

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "reader_assets"


def text(path):
    return path.read_text(encoding="utf-8")


def panel(image, left):
    # Match the axes of explain.triptych. Sample the center of each displayed
    # pixel so no titles, axes or colorbars are included in the overlays.
    centers = (np.arange(28) + .5) / 28
    rows = ((.165 + .69 * centers) * image.height).astype(int)
    cols = ((left + .282 * centers) * image.width).astype(int)
    return np.asarray(image.convert("RGB"))[np.ix_(rows, cols)].reshape(-1, 3)


def figure_data(folder):
    cases = json.loads(text(folder / "attribution.json"))["cases"]
    palette = matplotlib.colormaps["inferno"](np.linspace(0, 1, 256), bytes=True)[:, :3]
    levels = {tuple(rgb): i for i, rgb in enumerate(palette)}
    for i, case in enumerate(cases, 1):
        for model in ("cnn", "vit"):
            with Image.open(folder / f"{model}_{i}.png") as image:
                src = panel(image, .035).ravel().tolist()
                if case.setdefault("im", src) != src:
                    raise ValueError("Different input images in a paired figure")
                heat = panel(image, .342)
                case[model]["heat"] = [levels[tuple(rgb)] for rgb in heat]
            top = case[model]["top"]
            assert len(set(top)) == 5 and all(0 <= t < 49 for t in top)
        common = set(case["cnn"]["top"]) & set(case["vit"]["top"])
        assert len(common) == case["top5_overlap"]
    return dict(cases=cases, colors=palette.tolist())


def heat_widget(payload):
    # Prefer the low-confidence example; recompute labels on a fresh device.
    choices = []
    for c in sorted(payload["cases"], key=lambda c: c["index"] != 161):
        a, b = c["cnn"], c["vit"]
        yes = a["pred"] == b["pred"] == c["truth"]
        outcome = "都答对" if yes else "都答错"
        choices.append(f'<option value="{c["index"]}">#{c["index"]}　{outcome} · '
                       f'前五格重合 {c["top5_overlap"]} 格</option>')
    compact = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return (text(ASSETS / "heat.html").replace("__OPTIONS__", "".join(choices))
            .replace("__CASES__", compact))


def encode(file, mime):
    return "data:" + mime + ";base64," + base64.b64encode(file.read_bytes()).decode("ascii")


def build_reader(folder=ROOT, full=True):
    folder = Path(folder)
    payload = figure_data(folder / "figures")
    make_previews(folder / "figures", payload)
    source = folder / ("report.md" if full else "results.md")
    markdown = text(source)
    if full:
        discussion = text(ROOT / "analysis.md").split("\n", 3)[-1]
        discussion = re.sub(r"^## ", "### ", discussion, flags=re.M)
        markdown = markdown.replace("## 参考资料", "## 四项讨论\n" + discussion + "\n## 参考资料")
        markdown = re.sub(r"<!-- READER-LINK -->.*?<!-- END-READER-LINK -->",
                          "READERJUMPS", markdown, flags=re.S)
    else:
        markdown += ("\n\n## 热图叠加\n\n![热图](figures/heat-slider.gif)\n\n"
                     "## 水平差分\n\n![差分](figures/edge-slider.gif)\n")
    markdown = re.sub(r"<!--.*?-->", "", markdown, flags=re.S)
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    html = md.render(markdown)
    html = html.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    html = re.sub(r"<h2>([^<]+)</h2>", r'<h2 id="\1">\1</h2>', html)
    html = html.replace('<h2 id="AI 使用声明">', '<h2 id="ai-使用声明">')
    html = html.replace('<h3>同一个答案，两处不同的热点</h3>', '<h3 id="同一个答案两处不同的热点">同一个答案，两处不同的热点</h3>')
    html = html.replace('<h3>从热图想到边缘卷积</h3>', '<h3 id="从热图想到边缘卷积">从热图想到边缘卷积</h3>')
    html = html.replace("<p>READERJUMPS</p>",
        '<div class="shortcut"><a href="#heat">01　热图叠加 ↘<small>同一个答案，两处不同的热点</small></a>'
        '<a href="#edge">02　水平差分 ↘<small>误差一样，亮点还在原位吗？</small></a></div>')

    def link(m):
        url = unquote(m[1])
        if url in ("analysis.md", "report.md"):
            url = "#四项讨论" if url == "analysis.md" else "#top"
        elif url.startswith("report.md#"):
            url = url[len("report.md"):]
        if url.startswith(("https://", "http://", "#")):
            return 'href="' + escape(url, quote=True) + '"'
        item = folder / url
        if item.suffix not in (".csv", ".json"):
            raise ValueError(url)
        mime = "text/csv" if item.suffix == ".csv" else "application/json"
        return f'download="{item.name}" href="{encode(item, mime)}"'

    html = re.sub(r'href="([^"]+)"', link, html)
    for key, widget in (("heat", heat_widget(payload)), ("edge", text(ASSETS / "edge.html"))):
        pattern = r'<p><img src="figures/' + key + r'-slider.gif" [^>]+></p>'
        html, n = re.subn(pattern, lambda _: f'<section id="{key}" class="experiment">{widget}</section>',
                          html)
        if n != 1:
            raise ValueError("Expected one preview for " + key)
    html = re.sub(r'src="(figures/[\w-]+\.png)"',
                  lambda m: 'src="' + encode(folder / m[1], "image/png") + '"', html)
    document = text(ASSETS / "document.html")
    document = document.replace("__DISCUSSION__", '<a href="#四项讨论">讨论</a>' if full else "")
    destination = source.with_suffix(".html")
    destination.write_text(document.replace("__REPORT__", html), encoding="utf-8", newline="\n")
    print("Offline report:", destination)


if __name__ == "__main__":
    build_reader()
