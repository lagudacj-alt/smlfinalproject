"""
qr_generator.py  -  Makes Brewer ID cards (like the attendance project)
Group members: (put your names here)

Install first:  python -m pip install "qrcode[pil]"
Run:            python qr_generator.py
Cards are saved in the 'qr_codes' folder, e.g. 2024-0001_Juan_Dela_Cruz.png
"""
import os

import qrcode
from PIL import Image, ImageDraw, ImageFont

# ===== EDIT THIS LIST: (ID number, name) =====
PLAYERS = [
    ("2024-0001", "Member One"),
    ("2024-0002", "Member Two"),
    ("2024-0003", "Member Three"),
    ("2024-0004", "Member Four"),
]

FOLDER = "qr_codes"
CARD_W, CARD_H = 600, 850
COLORS = [(90, 50, 160), (30, 120, 150), (170, 60, 90), (60, 130, 70)]

os.makedirs(FOLDER, exist_ok=True)


def get_font(size):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def centered(draw, y, msg, font, fill="white"):
    box = draw.textbbox((0, 0), msg, font=font)
    draw.text(((CARD_W - (box[2] - box[0])) / 2, y), msg, font=font, fill=fill)


for i, (student_id, name) in enumerate(PLAYERS):
    # The game reads this format:  ID|number|name
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_H, box_size=12, border=2)
    qr.add_data(f"ID|{student_id}|{name}")
    qr.make(fit=True)
    qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGB").resize((440, 440))

    card = Image.new("RGB", (CARD_W, CARD_H), COLORS[i % len(COLORS)])
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle((20, 20, CARD_W - 20, CARD_H - 20), 30, outline="white", width=6)

    centered(draw, 50, "MASTER BREWER ID", get_font(46))
    centered(draw, 120, "Potion Brewing Lab", get_font(28))
    card.paste(qr_img, ((CARD_W - 440) // 2, 190))
    centered(draw, 665, name, get_font(46))
    centered(draw, 740, student_id, get_font(34))

    path = os.path.join(FOLDER, f"{student_id}_{name.replace(' ', '_')}.png")
    card.save(path)
    print("Saved", path)

print("Done! Print the cards in the 'qr_codes' folder.")
