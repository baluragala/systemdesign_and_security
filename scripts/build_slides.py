"""Build docs/index.html: a self-contained HTML deck from slides/src.

Usage: python scripts/build_slides.py
Open docs/index.html locally, or serve it with GitHub Pages (branch main, folder /docs).
Keys: ←/→ or space to move, N speaker notes, F fullscreen, O overview, P print/PDF.
"""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "slides" / "src"
OUT = ROOT / "docs" / "index.html"

CSS = r"""
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;background:#0b1222;overflow:hidden}
#stage{position:fixed;inset:0;display:flex;align-items:center;justify-content:center}
#deck{position:relative;width:1920px;height:1080px;transform-origin:center center;flex:none}
#deck>section{position:absolute;inset:0;width:1920px;height:1080px;overflow:hidden}
#deck>section:not(.active){display:none!important}
section aside{display:none}
section table{border-collapse:collapse}
section th,section td{text-align:left;padding:14px 18px;vertical-align:top}
section th{border-bottom:3px solid #14213D;font-weight:600}
section td{border-bottom:1px solid #D8D5CC}
section ul{padding-left:1.2em}
x-shape{display:inline-block;flex:none}
x-shape[kind="arrow-right"]{clip-path:polygon(0 30%,60% 30%,60% 0,100% 50%,60% 100%,60% 70%,0 70%)}
#bar{position:fixed;left:0;right:0;bottom:0;height:4px;background:rgba(255,255,255,.08);z-index:5}
#bar i{display:block;height:100%;background:#F29A4A;transition:width .2s}
#count{position:fixed;right:16px;bottom:12px;font:13px/1 'JetBrains Mono',monospace;color:#9AA5B1;z-index:5;opacity:.7}
#help{position:fixed;left:16px;bottom:12px;font:13px/1 'IBM Plex Sans',sans-serif;color:#9AA5B1;z-index:5;opacity:.7}
#notes{position:fixed;left:0;right:0;bottom:0;max-height:34vh;overflow:auto;background:#111a2e;color:#e6e9ef;
  font:18px/1.5 'IBM Plex Sans',sans-serif;padding:18px 28px 28px;border-top:2px solid #F29A4A;display:none;z-index:6}
body.shownotes #notes{display:block}
body.shownotes #stage{bottom:34vh}
body.overview{overflow:auto}
body.overview #stage{position:static;display:block;padding:24px}
body.overview #deck{transform:none!important;width:auto;height:auto;display:grid;grid-template-columns:repeat(auto-fill,384px);gap:20px;justify-content:center}
body.overview #deck>section,body.overview #deck>section:not(.active){display:flex!important;position:relative;transform:scale(.2);transform-origin:0 0;margin:0 -1536px -864px 0;cursor:pointer;outline:4px solid transparent}
body.overview #deck>section.active{outline-color:#F29A4A}
@media print{
  @page{size:1920px 1080px;margin:0}
  html,body{overflow:visible;background:none}
  #stage{position:static;display:block}
  #deck{transform:none!important;height:auto}
  #deck>section,#deck>section:not(.active){display:flex!important;position:relative;page-break-after:always;break-after:page}
  #bar,#count,#help,#notes{display:none!important}
}
"""

JS = r"""
const slides=[...document.querySelectorAll('#deck>section')];
const deck=document.getElementById('deck'),notes=document.getElementById('notes');
let i=Math.max(0,Math.min(slides.length-1,(parseInt(location.hash.slice(1))||1)-1));
function fit(){const s=document.getElementById('stage').getBoundingClientRect();
  deck.style.transform=document.body.classList.contains('overview')?'':`scale(${Math.min(s.width/1920,s.height/1080)})`;}
function show(n){i=Math.max(0,Math.min(slides.length-1,n));
  slides.forEach((s,k)=>s.classList.toggle('active',k===i));
  const a=slides[i].querySelector('aside');notes.textContent=a?a.textContent:'';
  document.getElementById('count').textContent=`${i+1} / ${slides.length}`;
  document.querySelector('#bar i').style.width=`${(i+1)/slides.length*100}%`;
  history.replaceState(null,'',`#${i+1}`);}
document.addEventListener('keydown',e=>{
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  const k=e.key;
  if(['ArrowRight','ArrowDown','PageDown',' ','Enter'].includes(k)){e.preventDefault();show(i+1);}
  else if(['ArrowLeft','ArrowUp','PageUp','Backspace'].includes(k)){e.preventDefault();show(i-1);}
  else if(k==='Home')show(0);else if(k==='End')show(slides.length-1);
  else if(k==='n'||k==='N'){document.body.classList.toggle('shownotes');fit();}
  else if(k==='f'||k==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();}
  else if(k==='o'||k==='O'||k==='Escape'){if(k==='Escape'&&!document.body.classList.contains('overview'))return;
    document.body.classList.toggle('overview');fit();if(document.body.classList.contains('overview'))slides[i].scrollIntoView({block:'center'});}
  else if(k==='p'||k==='P')window.print();
});
slides.forEach((s,k)=>s.addEventListener('click',()=>{if(document.body.classList.contains('overview')){document.body.classList.remove('overview');show(k);fit();}}));
let tx=null;
document.addEventListener('touchstart',e=>{tx=e.touches[0].clientX},{passive:true});
document.addEventListener('touchend',e=>{if(tx===null)return;const d=e.changedTouches[0].clientX-tx;if(Math.abs(d)>40)show(i+(d<0?1:-1));tx=null;});
window.addEventListener('resize',fit);
window.addEventListener('hashchange',()=>show((parseInt(location.hash.slice(1))||1)-1));
show(i);fit();
"""


def main() -> None:
    deck = json.loads((SRC / "deck.json").read_text())
    fonts = "\n".join(
        f'<link rel="stylesheet" href="{html.escape(f["href"])}">' for f in deck["faces"].values()
    )
    body = "\n".join((SRC / "slides" / f"{sid}.html").read_text().strip() for sid in deck["order"])
    title = html.escape(deck["title"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
{fonts}
<style>{CSS}</style></head>
<body>
<div id="stage"><div id="deck">
{body}
</div></div>
<div id="notes"></div><div id="bar"><i></i></div>
<div id="help">← → move · N notes · O overview · F fullscreen · P print/PDF</div><div id="count"></div>
<script>{JS}</script>
</body></html>
"""
    )
    (OUT.parent / ".nojekyll").write_text("")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(deck['order'])} slides)")


if __name__ == "__main__":
    main()
