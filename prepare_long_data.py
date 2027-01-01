"""Build the long-context evaluation set from public-domain Turkish works on tr.wikisource.

Each work is fetched as wikitext in bulk (50 pages per API request: the API rate-limits
anonymous clients hard), multi-page works are put in table-of-contents order from their own
[[/sub-page]] links, wikitext is reduced to plain text, tokenized with the CPT tokenizer and kept
only if it reaches --min-tokens. Page revision ids go to data/long/manifest.json.

Only official texts (laws: FSEK md. 31) and works whose authors died more than 70 years ago
are listed. Texts that profile real private persons (indictments, defences) are excluded.

    python ablation/prepare_long_data.py            # fetch + tokenize + write data/long/
"""

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from src.model.load import load_tokenizer  # noqa: E402

from checkpoints import CHECKPOINTS, public_path  # noqa: E402

API = "https://tr.wikisource.org/w/api.php"
WORKS = [
    "Nutuk",                              # Mustafa Kemal, 1927
    "Girid Cezire Tarihi",                # Ottoman-era history
    "Devlet Memurları Kanunu",            # law 657
    "743 Sayılı Türk Kanunu Medenisi",    # civil code 1926
    "Sevr Antlaşması",                    # treaty, 1920
    "Tarih-i Kamaniçe",                   # Ottoman-era history
    "Türk Ceza Kanunu",                   # law 5237
    "Yükseköğretim Kanunu",               # law 2547
]
# formatting templates whose last argument is running text; every other template is dropped
KEEP_TEMPLATES = {"center", "c", "larger", "x-larger", "xx-larger", "smaller", "small", "sc", "kısa-büyük harfler",
                  "büyük", "küçük", "bold", "italic", "ortala", "nowrap", "lang", "font-size"}


def api(**params):
    params.update(format="json", formatversion="2")
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "jamba-ablation-longctx/1.0 (research script)"})
    for attempt in range(10):
        time.sleep(1.0)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if attempt == 9 or e.code not in (429, 500, 502, 503, 504):
                raise
            wait = float(e.headers.get("Retry-After") or 10) + 2 * attempt
            print(f"  HTTP {e.code}, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
        except OSError:
            if attempt == 9:
                raise
            time.sleep(5 * (attempt + 1))


def subpages(root):
    titles, cont = [], {}
    while True:
        r = api(action="query", list="allpages", apprefix=root + "/", aplimit=500, apfilterredir="nonredirects", **cont)
        titles += [p["title"] for p in r["query"]["allpages"]]
        if "continue" not in r:
            return titles
        cont = r["continue"]


def contents(titles):
    """title -> (revid, wikitext), 50 titles per request."""
    out = {}
    for i in range(0, len(titles), 50):
        r = api(action="query", prop="revisions", rvprop="ids|content", rvslots="main", titles="|".join(titles[i:i + 50]))
        for p in r["query"]["pages"]:
            if "revisions" in p:
                rev = p["revisions"][0]
                out[p["title"]] = (rev["revid"], rev["slots"]["main"]["content"])
    return out


def strip_templates(text):
    """Remove {{...}} innermost-first; formatting templates keep their last argument."""
    pat = re.compile(r"\{\{([^{}]*)\}\}")

    def repl(m):
        parts = m.group(1).split("|")
        name = parts[0].strip().lower()
        args = [a for a in parts[1:] if "=" not in a.split("[[")[0]]
        return args[-1] if name in KEEP_TEMPLATES and args else ""

    while True:
        new = pat.sub(repl, text)
        if new == text:
            return new
        text = new


def links_in_order(wikitext, title, root):
    body = strip_templates(re.sub(r"<!--.*?-->", "", wikitext, flags=re.S))  # drops the prev/next header template
    out = []
    for target in re.findall(r"\[\[([^\]|#]+)", body):
        target = target.strip()
        if target.startswith("/"):
            target = title + target.rstrip("/")
        target = target.replace("_", " ")
        if target.startswith(root + "/") and target not in out:
            out.append(target)
    return out


def plain(wikitext):
    t = re.sub(r"<!--.*?-->", "", wikitext, flags=re.S)
    t = re.sub(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    t = strip_templates(t)
    t = re.sub(r"\[\[(?:Kategori|Category|Dosya|File|Resim|Image):[^\]]*\]\]", "", t, flags=re.I)
    t = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[\[([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", t)
    t = re.sub(r"<br\s*/?>", "\n", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"'{2,}", "", t)
    t = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", t, flags=re.M)
    lines = []
    for line in t.split("\n"):
        s = line.strip()
        if s.startswith(("{|", "|}", "|-", "__")):
            continue
        if s.startswith(("|", "!")):  # table cells: drop attributes before the last single |
            cells = re.split(r"\|\||!!", s.lstrip("|!"))
            s = " ".join(c.split("|")[-1].strip() for c in cells)
        lines.append(s)
    t = re.sub(r"[ \t\u00a0]+", " ", "\n".join(lines))
    return re.sub(r"\n\s*\n+", "\n\n", t).strip()


def fetch_work(root):
    pages = contents([root])
    pages.update(contents(subpages(root)))
    seen, order = set(), []

    def visit(title):
        if title in seen or title not in pages:
            return
        seen.add(title)
        order.append(title)
        for sub in links_in_order(pages[title][1], title, root):
            visit(sub)

    visit(next(iter(pages)))  # the root page (redirects resolved by the API)
    texts = [plain(pages[t][1]) for t in order]
    meta = [{"title": t, "revid": pages[t][0]} for t in order]
    return "\n\n".join(x for x in texts if x), meta, len(pages) - len(order)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-tokens", type=int, default=131072)
    p.add_argument("--out-dir", default=str(ROOT / "data" / "long"))
    args = p.parse_args()

    tok = load_tokenizer(CHECKPOINTS["cpt"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source": API, "min_tokens": args.min_tokens, "tokenizer": public_path(CHECKPOINTS["cpt"]), "works": []}
    for work in WORKS:
        text, pages, orphans = fetch_work(work)
        n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
        keep = n_tok >= args.min_tokens
        print(f"{work:36s} pages={len(pages):4d} unlinked={orphans:3d} chars={len(text):8d} tokens={n_tok:7d} "
              f"{'KEEP' if keep else 'skip'}", flush=True)
        entry = {"title": work, "pages": pages, "unlinked_subpages": orphans, "chars": len(text), "tokens": n_tok,
                 "kept": keep}
        if keep:
            name = re.sub(r"[^a-z0-9]+", "_", work.lower().translate(str.maketrans("çğıöşüâî", "cgiosuai"))).strip("_")
            (out / f"{name}.txt").write_text(text, encoding="utf-8")
            entry.update(file=f"{name}.txt", sha256=hashlib.sha256(text.encode()).hexdigest())
        manifest["works"].append(entry)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"kept {sum(w['kept'] for w in manifest['works'])} works -> {out}")


if __name__ == "__main__":
    main()
