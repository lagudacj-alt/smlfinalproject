"""
card_style.py  -  Shared design helpers for the QR cards (used by make_cards.py and qr_generator.py)
Group members: (put your names here)
"""
import math
import random

from PIL import Image, ImageDraw, ImageFont

CARD_W, CARD_H = 600, 850
GOLD = (255, 215, 90)


def get_font(size):
    """Try common bold fonts; fall back to the default if none is found."""
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def gradient(top, bottom):
    """A card-sized picture that fades from the top color to the bottom color."""
    img = Image.new("RGB", (CARD_W, CARD_H))
    d = ImageDraw.Draw(img)
    for y in range(CARD_H):
        t = y / (CARD_H - 1)
        d.line([(0, y), (CARD_W, y)], fill=tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)))
    return img


def star4(d, cx, cy, r, fill):
    """A four-point sparkle."""
    k = r * 0.25
    d.polygon([(cx, cy - r), (cx + k, cy - k), (cx + r, cy), (cx + k, cy + k),
               (cx, cy + r), (cx - k, cy + k), (cx - r, cy), (cx - k, cy - k)], fill=fill)


def sprinkle_stars(d, seed, avoid, count=55):
    """Tiny stars and dots in the background. `avoid` = list of (x0, y0, x1, y1) areas to leave clear."""
    rnd = random.Random(seed)
    for _ in range(count):
        x, y = rnd.randint(30, CARD_W - 30), rnd.randint(30, CARD_H - 30)
        if any(a[0] <= x <= a[2] and a[1] <= y <= a[3] for a in avoid):
            continue
        r = rnd.choice([2, 3, 4, 7])
        if r >= 7:
            star4(d, x, y, r, (255, 245, 210))
        else:
            d.ellipse((x - r, y - r, x + r, y + r), fill=(255, 245, 210))


def draw_frame(d):
    """Gold double border."""
    d.rounded_rectangle((14, 14, CARD_W - 14, CARD_H - 14), 34, outline=GOLD, width=7)
    d.rounded_rectangle((28, 28, CARD_W - 28, CARD_H - 28), 24, outline=(255, 255, 255), width=2)


def centered_text(d, y, msg, size, fill="white", max_width=CARD_W - 90):
    """Centered text with a dark outline. Long text shrinks to fit."""
    font = get_font(size)
    while d.textlength(msg, font=font) > max_width and size > 14:
        size -= 2
        font = get_font(size)
    width = d.textlength(msg, font=font)
    d.text(((CARD_W - width) / 2, y), msg, font=font, fill=fill, stroke_width=3, stroke_fill=(0, 0, 0))


def paste_qr(card, content, top, size=360, pad=22):
    """Put the QR code on a white rounded panel (black on white keeps it easy to scan)."""
    import qrcode                                   # imported here so other files can use this one without it
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_H, box_size=10, border=2)
    qr.add_data(content)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    img = img.resize((size, size), Image.NEAREST)   # NEAREST keeps the squares sharp
    x0 = (CARD_W - size) // 2 - pad
    d = ImageDraw.Draw(card)
    d.rounded_rectangle((x0, top, x0 + size + 2 * pad, top + size + 2 * pad), 28,
                        fill="white", outline=GOLD, width=5)
    card.paste(img, ((CARD_W - size) // 2, top + pad))
    return top + size + 2 * pad                     # y where the panel ends
