"""
qr_scanner.py  -  QR code part of the Potion Brewing Lab (scan AND generate)
Owner: (member name)

Scan test:      python qr_scanner.py
Make QR codes:  python qr_scanner.py make     (needs: python -m pip install "qrcode[pil]")
"""
import os
import sys

import cv2

_detector = cv2.QRCodeDetector()

# text in the QR codes (must match INGREDIENTS and RESET_CARD in potion_lab.py)
CARD_TEXTS = ["Dragon Scale", "Moon Dust", "Frog Toe", "Glitter",
              "Mystery Sock", "Phoenix Feather", "RESET"]


# ===================== SCANNING =====================
def read_qr(frame):
    """Return the text of a QR code in the frame, or '' if none is found."""
    text, _, _ = _detector.detectAndDecode(frame)
    return text.strip()


# ===================== GENERATING =====================
def generate_qr(text, folder="cards"):
    """Save a QR code image for `text` into `folder` and return the file path."""
    import qrcode   # imported here so the game still runs if qrcode is not installed

    os.makedirs(folder, exist_ok=True)
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_H, box_size=12, border=3)
    qr.add_data(text)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    path = os.path.join(folder, text.replace(" ", "_") + ".png")
    img.save(path)
    return path


def generate_all(folder="cards"):
    """Make a QR code for every text in CARD_TEXTS."""
    for text in CARD_TEXTS:
        print("Saved", generate_qr(text, folder))


# ===================== TEST MODES =====================
def scan_test():
    cap = cv2.VideoCapture(0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        code = read_qr(frame)
        cv2.putText(frame, f"QR: {code}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("QR test (press Q)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "make":
        generate_all()
    else:
        scan_test()
