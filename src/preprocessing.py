import html
import re
import unicodedata
from datetime import datetime

import spacy

import bio
from builder import verify

BLOCK_TAGS = {"br", "p", "div", "tr", "li", "table", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6"}
TAG_RE = re.compile(
    r"</?(html|body|head|style|script|p|div|br|span|b|i|u|strong|em|table|thead|tbody|tr|td|th|ul|ol|li|a|h[1-6]|font|center)(?=[\s/>])[^>]*>",
    re.I,
)
ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);")
CHAR_MAP = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\t": " ",
    "\r": "", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u00ad": "",
    "\ufb01": "fi", "\ufb02": "fl",
}
SPACE_RULES = [
    (re.compile(r" {2,}"), " "),
    (re.compile(r" +\n"), "\n"),
    (re.compile(r"\n +"), "\n"),
    (re.compile(r"\n{3,}"), "\n\n"),
    (re.compile(r"\A\s+|\s+\Z"), ""),
]
DATE_FORMATS = ["%d/%m/%Y", "%B %d, %Y", "%d %B %Y", "%Y-%m-%d", "%b %d, %Y", "%d-%b-%Y", "%B %d %Y"]

TAGGER = spacy.load("en_core_web_md", disable=["ner", "parser", "lemmatizer"])
TAGGER.tokenizer.suffix_search = bio.NLP.tokenizer.suffix_search
bio.add_abbreviations(TAGGER.tokenizer)


def tag_repl(m):
    name = m.group(1).lower()
    if name in BLOCK_TAGS:
        return "\n"
    if name in ("td", "th"):
        return " "
    return ""


def sub_pairs(pairs, pattern, repl):
    s = "".join(c for c, _ in pairs)
    out = []
    pos = 0
    for m in pattern.finditer(s):
        out.extend(pairs[pos:m.start()])
        idx = pairs[m.start()][1]
        out.extend((ch, idx) for ch in repl(m))
        pos = m.end()
    out.extend(pairs[pos:])
    return out


def map_chars(pairs):
    out = []
    for ch, i in pairs:
        if ch in CHAR_MAP:
            out.extend((c, i) for c in CHAR_MAP[ch])
        elif ch != "\n" and unicodedata.category(ch) == "Cc":
            out.append((" ", i))
        else:
            out.append((ch, i))
    return out


def clean(text):
    pairs = [(ch, i) for i, ch in enumerate(text)]
    pairs = sub_pairs(pairs, TAG_RE, tag_repl)
    pairs = sub_pairs(pairs, ENTITY_RE, lambda m: html.unescape(m.group()))
    pairs = map_chars(pairs)
    for pattern, replacement in SPACE_RULES:
        pairs = sub_pairs(pairs, pattern, lambda m, r=replacement: r)
    return "".join(c for c, _ in pairs), [i for _, i in pairs]


def remap_spans(spans, new2old):
    first = {}
    last = {}
    for j, i in enumerate(new2old):
        first.setdefault(i, j)
        last[i] = j
    kept = []
    lost = []
    for sp in spans:
        idx = [i for i in range(sp["start"], sp["end"]) if i in first]
        if not idx:
            lost.append(sp)
            continue
        new = dict(sp)
        new["start"] = first[idx[0]]
        new["end"] = last[idx[-1]] + 1
        kept.append(new)
    return kept, lost


def pos_tag(text):
    return [(t.text, t.idx, t.idx + len(t.text), t.pos_, t.tag_) for t in TAGGER(text) if not t.is_space]


def preprocess(text):
    clean_text, new2old = clean(text)
    toks = pos_tag(clean_text)
    return {
        "text": clean_text,
        "new2old": new2old,
        "tokens": [t[0] for t in toks],
        "offsets": [[t[1], t[2]] for t in toks],
        "pos": [t[3] for t in toks],
        "tag": [t[4] for t in toks],
    }


def preprocess_labeled(doc):
    clean_text, new2old = clean(doc["text"])
    core, lost_core = remap_spans(doc["core"], new2old)
    extra, lost_extra = remap_spans(doc["extra"], new2old)
    for sp in core + extra:
        sp["text"] = clean_text[sp["start"]:sp["end"]]
    out = dict(doc)
    out.update({"text": clean_text, "core": core, "extra": extra, "dropped": len(lost_core) + len(lost_extra)})
    verify(out)
    b = bio.to_bio(out)
    toks = pos_tag(clean_text)
    assert [t[0] for t in toks] == b["tokens"], doc.get("id")
    out.update({
        "tokens": b["tokens"],
        "offsets": b["offsets"],
        "tags": b["tags"],
        "bad": b["bad"],
        "pos": [t[3] for t in toks],
        "tag": [t[4] for t in toks],
    })
    return out


def normalize_date(s):
    t = re.sub(r"(\d+)(?:st|nd|rd|th)\b", r"\1", s.strip())
    t = re.sub(r"\s+of\s+", " ", t, flags=re.I)
    t = re.sub(r"\s+", " ", t)
    if re.fullmatch(r"\d{4}", t):
        return t
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(t, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None