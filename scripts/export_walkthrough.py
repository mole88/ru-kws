"""Turn the checked-in notebook outputs into one offline, print-friendly HTML file."""
import base64
from html import escape
import json
from pathlib import Path
import mistune

ROOT = Path(__file__).resolve().parents[1]
BOOKS = sorted((ROOT / "notebooks").glob("0[1-3]_*.ipynb"))
SECTIONS = {p.name: f"part-{i}" for i, p in enumerate(BOOKS, 1)}
ALT = ("Energy shifts from the 400 Hz band to the 1,000 Hz band after 1.5 s.",
       "Action errors: original 36, labels only 25, logit KD 24, feature KD 20, Whisper reference 10.",
       "Two actions fire at 0.5 and 1.6 seconds; an isolated early spike is rejected.")


class OfflineRenderer(mistune.HTMLRenderer):
    def link(self, text, url, title=None):
        target = SECTIONS.get(Path(url).name)
        return f'<a href="#{target}">{text}</a>' if target else text


STYLE = """
* {box-sizing:border-box} html {scroll-behavior:smooth} body {margin:0;background:#f3f5f2;color:#182a2d;font:16px/1.55 system-ui,sans-serif}
main,header {max-width:920px;margin:auto;padding:2rem clamp(1rem,5vw,4rem)} header {padding-bottom:1.2rem}
main {background:white;border-top:4px solid #16665e} h1,h2 {line-height:1.15;letter-spacing:-.03em}
h1 {font-size:clamp(1.75rem,4vw,2.4rem)} h2 {margin-top:2rem;font-size:1.43rem} figure {margin:1rem 0}
img {max-width:100%;height:auto} pre {padding:.75rem 1rem;overflow:auto;background:#f4f6f7;font:14px/1.5 ui-monospace,monospace}
summary {cursor:pointer;font-size:.86rem;color:#436769} details {border-left:2px solid #d5e0dc;padding-left:.65rem}
a {color:#11665f} nav a {display:inline-block;margin-right:1rem} section+section {margin-top:2.5rem;border-top:1px solid #abc4bc;padding-top:1.4rem}
.kicker {color:#426661;font-size:.76rem;font-weight:650;letter-spacing:.13em;text-transform:uppercase}
@media print {body,main {background:white} main,header {max-width:none;padding:0;border:0} header,details {display:none} section+section {break-before:page;border:0} figure,pre {break-inside:avoid} a {color:inherit}}
"""


def build():
    if len(BOOKS) != len(ALT):
        raise ValueError("Expected three walkthroughs")
    md = mistune.create_markdown(renderer=OfflineRenderer(escape=True))
    sections = []
    for path, alt in zip(BOOKS, ALT, strict=True):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        chunks = []
        figures = 0
        for cell in cells:
            source = "".join(cell["source"])
            if cell["cell_type"] == "markdown":
                chunks.append(md(source))
                continue
            if cell["cell_type"] != "code":
                continue
            chunks.append("<details><summary>Show Python</summary><pre>" + escape(source) + "</pre></details>")
            for out in cell["outputs"]:
                if out["output_type"] == "stream":
                    chunks.append("<pre>" + escape("".join(out["text"]).rstrip()) + "</pre>")
                elif "image/png" in out.get("data", {}):
                    png = "".join(out["data"]["image/png"]).strip()
                    if not base64.b64decode(png, validate=True).startswith(b"\x89PNG\r\n\x1a\n"):
                        raise ValueError("Expected a PNG figure")
                    chunks.append(f'<figure><img alt="{escape(alt)}" src="data:image/png;base64,{png}"></figure>')
                    figures += 1
                else:
                    raise ValueError("Unexpected notebook output")
        if figures != 1:
            raise ValueError(f"Run {path.name} before exporting")
        sections.append(f'<section id="{SECTIONS[path.name]}">' + "\n".join(chunks) + "</section>")
    body = "\n".join(sections)
    header = '<header><p class="kicker">Russian keyword spotting · Defense walkthrough</p><nav aria-label="Contents"><a href="#part-1">01 · Architecture</a><a href="#part-2">02 · Results</a><a href="#part-3">03 · Streaming</a></nav></header>'
    page = f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Russian keyword spotting | Defense walkthrough</title><style>{STYLE}</style>{header}<main>{body}</main></html>'
    out = ROOT / "dist/ru-kws-defense.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    build()
