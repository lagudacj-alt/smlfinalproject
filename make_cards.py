"""
Makes printable QR cards for the Potion Brewing Lab.
Group members: (put your names here)

Install first:  python -m pip install "qrcode[pil]"
Run:            python make_cards.py
Cards are saved in a folder called 'cards'.
"""
import os

import qrcode
from PIL import Image, ImageDraw, ImageFont

# text in the QR (must match potion_lab.py exactly) -> card color (R, G, B)
CARDS = {
    "Dragon Scale":    (200, 50, 40),
    "Moon Dust":       (60, 70, 170),
    "Frog Toe":        (50, 150, 70),
    "Glitter":         (210, 90, 190),
    "Mystery Sock":    (230, 140, 30),
    "Phoenix Feather": (220, 90, 20),
    "RESET":           (80, 80, 80),
}

CARD_W, CARD_H = 600, 800
os.makedirs("cards", exist_ok=True)


def get_font(size):
    """Try a common font; fall back to the default if it is missing."""
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


for text, color in CARDS.items():
    # QR itself stays black on white so the camera can read it easily
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_H, box_size=12, border=2)
    qr.add_data(text)
    qr.make(fit=True)
    qr_img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    qr_img = qr_img.resize((460, 460))

    card = Image.new("RGB", (CARD_W, CARD_H), color)         # colored background
    draw = ImageDraw.Draw(card)
    draw.rounded_rectangle((20, 20, CARD_W - 20, CARD_H - 20), 30, outline="white", width=6)

    title = text.upper()
    font = get_font(52)
    box = draw.textbbox((0, 0), title, font=font)
    draw.text(((CARD_W - (box[2] - box[0])) / 2, 60), title, font=font, fill="white")

    card.paste(qr_img, ((CARD_W - 460) // 2, 190))            # QR in the middle

    sub = "Potion Ingredient" if text != "RESET" else "Start Over"
    font2 = get_font(34)
    box2 = draw.textbbox((0, 0), sub, font=font2)
    draw.text(((CARD_W - (box2[2] - box2[0])) / 2, 700), sub, font=font2, fill="white")

    path = os.path.join("cards", text.replace(" ", "_") + ".png")
    card.save(path)
    print("Saved", path)

print("Done! Print the images in the 'cards' folder.")
