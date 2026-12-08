from gliner import GLiNER

model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")

text = "Invoice from Nile Delta Packaging LLC, Plot 14, Tenth of Ramadan City. Invoice date 15 March 2026, due date 30 April 2026. Total EGP 48,500."
labels = ["organization", "location", "date", "due date", "total amount"]

for entity in model.predict_entities(text, labels, threshold=0.5):
    print(entity["label"], "|", entity["text"], "|", round(entity["score"], 2))