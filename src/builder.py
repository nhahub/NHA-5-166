class DocBuilder:
    def __init__(self):
        self.text = ""
        self.core = []
        self.extra = []

    def t(self, s):
        self.text += s
        return self

    def e(self, s, core=None, extra=None):
        start = len(self.text)
        self.text += s
        end = len(self.text)
        if core:
            self.core.append({"start": start, "end": end, "label": core, "text": s})
        if extra:
            self.extra.append({"start": start, "end": end, "label": extra, "text": s})
        return self

    def build(self):
        doc = {"text": self.text, "core": self.core, "extra": self.extra}
        verify(doc)
        return doc


def verify(doc):
    text = doc["text"]
    for group in ("core", "extra"):
        for ent in doc[group]:
            assert text[ent["start"]:ent["end"]] == ent["text"], f"bad offset: {ent}"
    spans = sorted(doc["core"], key=lambda x: x["start"])
    for a, b in zip(spans, spans[1:]):
        assert a["end"] <= b["start"], f"overlapping core entities: {a} and {b}"