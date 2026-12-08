import spacy
from spacy.util import compile_suffix_regex
from spacy.lang.en import English
ABBREVIATIONS = ["Ltd.", "Inc.", "Corp.", "Co."]


def add_abbreviations(tokenizer):
    for abbr in ABBREVIATIONS:
        tokenizer.add_special_case(abbr, [{"ORTH": abbr[:-1]}, {"ORTH": "."}])


NLP = spacy.blank("en")
suffixes = list(English.Defaults.suffixes) + [r"(?<=[A-Za-z0-9])\."]
NLP.tokenizer.suffix_search = compile_suffix_regex(suffixes).search
add_abbreviations(NLP.tokenizer)


def tokenize(text):
    return [(t.text, t.idx, t.idx + len(t.text)) for t in NLP(text) if not t.is_space]



def to_bio(doc):
    toks = tokenize(doc["text"])
    tags = ["O"] * len(toks)
    bad = []

    for ent in sorted(doc["core"], key=lambda e: e["start"]):
        inside = []
        straddle = []

        for i, (_, s, e) in enumerate(toks):
            # Tokens fully inside the entity
            if s >= ent["start"] and e <= ent["end"]:
                inside.append(i)

            # Token overlaps an entity boundary
            elif s < ent["start"] < e or s < ent["end"] < e:
                token_text = doc["text"][s:e]

                # Allow trailing punctuation outside the entity
                if (
                    s < ent["end"] < e
                    and s >= ent["start"]
                    and token_text[:ent["end"] - s]
                    == doc["text"][s:ent["end"]]
                    and token_text[ent["end"] - s:].strip()
                    and all(not ch.isalnum() for ch in token_text[ent["end"] - s:])
                ):
                    inside.append(i)
                else:
                    straddle.append(i)

        if not inside or straddle:
            bad.append(ent)
            continue

        tags[inside[0]] = "B-" + ent["label"]
        for i in inside[1:]:
            tags[i] = "I-" + ent["label"]

    return {
        "tokens": [t[0] for t in toks],
        "offsets": [[t[1], t[2]] for t in toks],
        "tags": tags,
        "bad": bad,
    }



def bio_to_spans(text, offsets, tags):
    spans = []
    cur = None
    for (s, e), tag in zip(offsets, tags):
        if tag.startswith("B-") or (tag.startswith("I-") and (cur is None or cur["label"] != tag[2:])):
            if cur:
                spans.append(cur)
            cur = {"start": s, "end": e, "label": tag[2:]}
        elif tag.startswith("I-"):
            cur["end"] = e
        else:
            if cur:
                spans.append(cur)
            cur = None
    if cur:
        spans.append(cur)
    for sp in spans:
        sp["text"] = text[sp["start"]:sp["end"]]
    return spans