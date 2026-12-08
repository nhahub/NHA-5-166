import random

import fitz
from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas

LAYOUTS = {
    "clean": {"font": "Helvetica", "size": 10, "margin": 56, "leading": 14, "bar": True},
    "serif": {"font": "Times-Roman", "size": 11, "margin": 64, "leading": 15, "bar": False},
    "mono": {"font": "Courier", "size": 9, "margin": 48, "leading": 12, "bar": False},
}


BOLD = {"Helvetica": "Helvetica-Bold", "Times-Roman": "Times-Bold", "Courier": "Courier-Bold"}


def is_heading(line):
    s = line.strip()
    return 3 <= len(s) <= 32 and s == s.upper() and any(ch.isalpha() for ch in s) and ":" not in s and "|" not in s


def table_cells(line):
    if ":" in line:
        return None
    cells = [x.strip() for x in line.split(" | ")]
    return cells if len(cells) == 3 else None


def render_pdf(doc, path, layout="clean"):
    cfg = LAYOUTS[layout]
    font, size, leading, margin = cfg["font"], cfg["size"], cfg["leading"], cfg["margin"]
    bold = BOLD[font]
    width, height = A4
    text_w = width - 2 * margin
    c = canvas.Canvas(path, pagesize=A4)
    y = height - margin
    if cfg["bar"]:
        c.setFillGray(0.85)
        c.rect(0, height - 28, width, 28, fill=1, stroke=0)
        c.setFillGray(0)
    for i, line in enumerate(doc["text"].split("\n")):
        cells = table_cells(line)
        heading = is_heading(line)
        title = i == 0 and 0 < len(line) <= 40 and ":" not in line and not heading
        if cells:
            if y < margin + leading:
                c.showPage()
                y = height - margin
            x = margin
            c.setFont(font, size)
            for cw, cell in zip([text_w * 0.46, text_w * 0.2, text_w * 0.34], cells):
                c.rect(x, y - 4, cw, leading, stroke=1, fill=0)
                c.drawString(x + 3, y, cell)
                x += cw
            y -= leading
            continue
        if heading:
            f, s = bold, size + 2
            y -= 6
        elif title:
            f, s = bold, size + 3
        else:
            f, s = font, size
        for piece in simpleSplit(line, f, s, text_w) or [""]:
            if y < margin:
                c.showPage()
                y = height - margin
            c.setFont(f, s)
            c.drawString(margin, y, piece)
            if heading:
                c.line(margin, y - 3, width - margin, y - 3)
            y -= leading if s == size else leading + 3
    c.save()


def pdf_to_png(pdf_path, png_path, zoom=2):
    pdf = fitz.open(pdf_path)
    pix = pdf[0].get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    pix.save(png_path)
    pages = len(pdf)
    pdf.close()
    return pages


def degrade(png_path, out_path, seed=None):
    rng = random.Random(seed)
    img = Image.open(png_path).convert("RGB")
    img = img.rotate(rng.uniform(-1.5, 1.5), expand=True, fillcolor=(255, 255, 255))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 0.8)))
    noise = Image.effect_noise(img.size, rng.uniform(10, 40)).convert("RGB")
    img = Image.blend(img, noise, 0.06)
    img.save(out_path, "JPEG", quality=rng.randint(55, 85))