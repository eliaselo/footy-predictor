"""Build the one file elias hands to another app builder (brief + standalone page + a copy of the matches).

  python app/build.py data.json out.md     # data.json comes from `python -m footy export-web`

The page reads the live file that .github/workflows/app-matches.yml publishes, and falls back to the copy beside it.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIVE = "https://raw.githubusercontent.com/eliaselo/footy-predictor/app-data/matches.json"
LOAD = """// Address of the live match file, rebuilt four times a day.
const LIVE_MATCHES='%s';
const good=d=>d&&Array.isArray(d.matches)&&d.groups&&d.list&&d.updated;
async function get(u){const c=new AbortController(),t=setTimeout(()=>c.abort(),12000);
 try{const r=await fetch(u,{signal:c.signal,cache:'no-cache'}),d=r.ok?await r.json():null;return good(d)?d:null}catch{return null}finally{clearTimeout(t)}}
// The newest of: the live file, the file that came with the app, and the last copy saved on this phone.
async function load(){let old=null;try{old=JSON.parse(localStorage.getItem('matches'))}catch{}
 const all=[...await Promise.all([LIVE_MATCHES,'matches.json'].filter(Boolean).map(get)),old].filter(good).sort((a,b)=>b.updated.localeCompare(a.updated));
 if(all[0])try{localStorage.setItem('matches',JSON.stringify(all[0]))}catch{}return all[0]||null}
const start=async()=>{const h=null;D=await load();if(!D){$('lead').textContent='The matches could not be loaded. Check your internet and open the app again.';return}
""" % LIVE


def cut(s, a, b, new):
    """Replace from a up to (not including) b. Both must be there, so a changed page fails loudly."""
    assert s.count(a) == 1, a
    i = s.index(a)
    return s[:i] + new + s[s.index(b, i):]


def standalone(page):
    page = cut(page, '<meta name="claude:search"', '<meta name="viewport"', "")
    page = cut(page, "async function connect()", "function record()", "")
    page = cut(page, "window.claude?.hot?.snapshot(", "const start=async", "")
    page = cut(page, "const start=async", "\n try{const v=JSON.parse(localStorage.getItem('list-view'))", LOAD)
    page = cut(page, "window.claude?.hot?.ready?", "\n}\n</script>", "start();")
    page = cut(page, "(mem?'Saved in this browser only.'", "+(done.length", "'Saved on this phone only.'")
    page = page.replace("drawBets();connect()}", "drawBets()}")
    for a, b in (("if(col)try{await col.doc(b.id).set(b)}", "keep();say(`Saved"), ("if(col)try{await col.doc(id).delete()}", "\n"),
                 ("if(col)try{await col.doc(id).set(n)}", "\n")):
        page = cut(page, a, b, "" if b != "\n" else "keep()}")
    page = page.replace("const old=bets;bets", "bets").replace("const old=bets,b=", "const b=")
    page = page.replace("col=null,mem=true,", "").replace("if(mem)try", "try")
    for left in ("claude", "col.", "(col)", "(mem", "old=bets"):
        assert left not in page.lower(), left
    return page


def lean(d):
    """The same file format with less in it: matches still to come when it was made, and only results the app may need."""
    day = d["updated"][:10]
    sel = lambda m: {c: [None if x is None else round(x, 3) for x in v] for c, v in m["sel"].items()}
    ms = [{**m, "sel": sel(m)} for m in d["matches"] if m["date"] >= day]
    rs = [{k: r[k] for k in ("date", "home", "away", "score", "half", "corners")} for r in d["results"] if r["date"] >= day]
    return {**d, "matches": ms, "results": rs}


def main(src, out):
    data = lean(json.loads(Path(src).read_text()))
    page = standalone((HERE.parent / "webpage" / "index.html").read_text())
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    text = (HERE / "brief.md").read_text().replace("{{LIVE}}", LIVE) + "```html\n" + page.strip() + "\n```\n\n## The match file\n\n" \
        "Save this as `matches.json` beside `index.html`.\n\n```json\n" + body + "\n```\n"
    Path(out).write_text(text)
    print(out, len(text.encode()), "bytes;", len(data["matches"]), "matches")


if __name__ == "__main__":
    main(*sys.argv[1:3])
