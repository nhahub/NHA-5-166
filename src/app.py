import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr
from PIL import Image, ImageDraw

from pipeline import process_document

COLORS = {
    "PER": "#d62728", "ORG": "#2ca02c", "LOC": "#9467bd", "DATE": "#1f77b4",
    "PRODUCT": "#17becf", "REF": "#e6194b", "TOTAL": "#ff7f0e", "TAX": "#bcbd22",
    "DUE_DATE": "#3a3acf", "EMAIL_ADDRESS": "#8c564b", "PHONE": "#e377c2",
}
DEFAULT_COLOR = "#7f7f7f"


def draw_overlay(result):
    layout = result.get("layout") or {}
    png = layout.get("image")
    if not png:
        return None
    img = Image.open(io.BytesIO(png)).convert("RGB")
    d = ImageDraw.Draw(img)
    used = []
    for e in result["entities"]:
        color = COLORS.get(e["label"], DEFAULT_COLOR)
        hit = False
        for w in layout["words"]:
            if w["start"] < e["end"] and e["start"] < w["end"]:
                d.rectangle(w["box"], outline=color, width=3)
                hit = True
        if hit and e["label"] not in used:
            used.append(e["label"])

    strip = Image.new("RGB", (img.width, 40), "white")
    sd = ImageDraw.Draw(strip)
    x = 10
    for label in used:
        sd.rectangle([x, 12, x + 16, 28], fill=COLORS.get(label, DEFAULT_COLOR))
        sd.text((x + 22, 14), label, fill="black")
        x += 22 + 9 * len(label) + 20
    out = Image.new("RGB", (img.width, img.height + 40), "white")
    out.paste(strip, (0, 0))
    out.paste(img, (0, 40))
    return out


def run(file, text, mode):
    tmp = None
    if file:
        path = getattr(file, "name", file)
    elif text and text.strip():
        tmp = tempfile.NamedTemporaryFile(
            "w", suffix=".txt", delete=False, encoding="utf-8"
        )
        tmp.write(text)
        tmp.close()
        path = tmp.name
    else:
        return "", [], {"error": "ارفع ملف أو اكتب نص"}, None
    try:
        result = process_document(path, return_layout=True, mode=mode)
    finally:
        if tmp:
            os.remove(tmp.name)
    image = draw_overlay(result)
    result.pop("layout", None)
    rows = [
        [e["text"], e["label"], e["source"], e["conflict"]]
        for e in result["entities"]
    ]
    return result["doc_type"], rows, result, image


with gr.Blocks(title="Document Entity Extraction") as demo:
    gr.Markdown("# Document Entity Extraction")
    with gr.Row():
        with gr.Column():
            file_in = gr.File(
                label="ارفع صورة أو PDF",
                file_types=[".pdf", ".png", ".jpg", ".jpeg"],
            )
            text_in = gr.Textbox(label="أو الصق نص مباشر (من غير OCR)", lines=6)
            mode_in = gr.Radio(
                [("Trained", "trained"), ("Zero-shot", "zeroshot"), ("Hybrid", "hybrid")],
                value="hybrid",
                label="المسار",
            )
            btn = gr.Button("استخرج", variant="primary")
        with gr.Column():
            doc_type_out = gr.Textbox(label="نوع المستند")
            table_out = gr.Dataframe(
                headers=["text", "label", "source", "conflict"], label="الكيانات"
            )
    image_out = gr.Image(label="الصورة المعلّمة", type="pil")
    json_out = gr.JSON(label="JSON")
    btn.click(
        run,
        [file_in, text_in, mode_in],
        [doc_type_out, table_out, json_out, image_out],
    )

if __name__ == "__main__":
    demo.launch()