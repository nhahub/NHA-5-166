import spacy

nlp = spacy.load("en_core_web_md")

texts = [
    "We received an order from Ahmed Mahmoud of Vodafone in Cairo on 15 March 2026 for 10 Dell XPS 15 laptops, ref: ORD-48291",
    "Invoice INV-2026-0045 from Dell Technologies, Cairo Office, due 30/04/2026, total EGP 48,500",
    "Dear Ms. Sara Ali, please find attached PO#7731 for 25 HP ProBook 450 G9 laptops",
    "Mohamed Essam, Software Engineer at Orange Egypt, studied at Cairo University from 2019 to 2023",
    "Meeting at the Nile Hotel in Alexandria on March 3rd regarding order ORD-90412",
]

for text in texts:
    doc = nlp(text)
    print(text)
    for ent in doc.ents:
        print("   ", ent.text, "->", ent.label_)
    print()
    