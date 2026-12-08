import argparse
import io
import os

from PIL import Image, ImageDraw, ImageFont

from pipeline import process_document

PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080",
    "#9a6324", "#800000", "#808000", "#000075", "#f032e6", "#469990",
]
_label_colors = {}


def color_for(label):
    if label not in _label_colors:
        _label_colors[label] = PALETTE[len(_label_colors) % len(PALETTE)]
    return _label_colors[label]


def get_scale(img, words):
    """الإحداثيات أصلاً بالبكسل بتاع الصورة، إلا لو كانت نسبية 0-1."""
    max_x = max((w["box"][2] for w in words), default=1)
    if max_x <= 1.5:
        return img.width, img.height
    return 1.0, 1.0


def entity_boxes(entity, words):
    """بترجّع قايمة مستطيلات، واحد لكل سطر."""
    ws = [w for w in words if w["start"] < entity["end"] and w["end"] > entity["start"]]
    if not ws:
        return []
    lines = []
    for w in ws:
        cy = (w["box"][1] + w["box"][3]) / 2
        for ln in lines:
            if ln["y0"] <= cy <= ln["y1"]:
                ln["x0"] = min(ln["x0"], w["box"][0])
                ln["x1"] = max(ln["x1"], w["box"][2])
                ln["y0"] = min(ln["y0"], w["box"][1])
                ln["y1"] = max(ln["y1"], w["box"][3])
                break
        else:
            lines.append({"x0": w["box"][0], "y0": w["box"][1],
                          "x1": w["box"][2], "y1": w["box"][3]})
    return [(l["x0"], l["y0"], l["x1"], l["y1"]) for l in lines]


def draw_overlay(path, result=None):
    """بترجّع صورة PIL عليها الصناديق الملونة + legend."""
    if result is None:
        result = process_document(path, return_layout=True)
    layout = result["layout"]
    img = Image.open(io.BytesIO(layout["image"])).convert("RGB")
    words = layout["words"]
    sx, sy = get_scale(img, words)

    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    used = []

    for e in result["entities"]:
        boxes = entity_boxes(e, words)
        if not boxes:
            continue
        c = color_for(e["label"])
        for i, (bx0, by0, bx1, by1) in enumerate(boxes):
            x0, y0, x1, y1 = bx0 * sx, by0 * sy, bx1 * sx, by1 * sy
            draw.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=c, width=2)
            if i == 0:
                draw.text((x0, max(0, y0 - 12)), e["label"], fill=c, font=font)
        if e["label"] not in used:
            used.append(e["label"])

    # legend أسفل الصورة
    legend_h = 30 + 22 * ((len(used) + 3) // 4)
    canvas = Image.new("RGB", (img.width, img.height + legend_h), "white")
    canvas.paste(img, (0, 0))
    d2 = ImageDraw.Draw(canvas)
    col_w = img.width // 4
    for i, lab in enumerate(used):
        x = 10 + (i % 4) * col_w
        y = img.height + 10 + (i // 4) * 22
        d2.rectangle([x, y, x + 14, y + 14], fill=color_for(lab))
        d2.text((x + 20, y + 1), lab, fill="black", font=font)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out = args.out
    if not out:
        os.makedirs("outputs/overlay", exist_ok=True)
        name = os.path.splitext(os.path.basename(args.path))[0]
        out = os.path.join("outputs", "overlay", name + ".png")

    draw_overlay(args.path).save(out)
    print("saved:", out)


if __name__ == "__main__":
    main()