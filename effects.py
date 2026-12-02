"""
effects.py  -  Live camera effects for each potion (the payoff after stirring!)
Owner: (member name)

Each potion has a list of effect "kinds" in POTION_EFFECTS. draw_effects() paints
them on top of the camera picture around the player's face.

Test this file alone:  python effects.py   (N = next effect, Q = quit)
"""
import colorsys
import math

import cv2
import numpy as np

# potion name -> effects that play on your face. Add or change them freely!
POTION_EFFECTS = {
    "Potion of Night Fire": ["fire"],
    "Potion of Hot Ribbit": ["ribbit", "fire"],
    "Potion of Disco Dragon": ["disco", "glitter"],
    "Potion of Smelly Smoke": ["smoke"],
    "Potion of Fire Resistance": ["icefire"],
    "Potion of Midnight Hops": ["hop"],
    "Potion of Sparkle Hair": ["glitter"],
    "Potion of Invisibility Soda": ["fade"],
    "Potion of Sunrise Glow": ["sunrise"],
    "Potion of Shiny Frog Voice": ["ribbit", "glitter"],
    "Potion of Extreme Hiccups": ["hiccup"],
    "Potion of Reborn Ribbit": ["ribbit", "sunrise"],
    "Potion of Fancy Feet": ["disco", "confetti"],
    "Potion of Rainbow Wings": ["wings"],
    "Potion of Smoky Socks": ["smoke"],
    "Super Sparkle Sunrise": ["sunrise", "glitter"],
    "Legendary Hiccup Show": ["hiccup", "confetti"],
    "Failed Sludge": ["slime"],
}


# ===================== small helpers =====================
def _rnd(i, salt):
    """Stable pseudo-random number 0..1 for particle i (so particles do not flicker)."""
    v = math.sin(i * 12.9898 + salt * 78.233) * 43758.5453
    return v - math.floor(v)


def _rainbow(h):
    """Hue 0..1 -> BGR color."""
    r, g, b = colorsys.hsv_to_rgb(h % 1, 1, 1)
    return int(b * 255), int(g * 255), int(r * 255)


def _tint(frame, color, alpha):
    """Color the whole picture a little."""
    layer = np.full_like(frame, color)
    cv2.addWeighted(layer, alpha, frame, 1 - alpha, 0, frame)


def _text(frame, msg, pos, scale, color):
    cv2.putText(frame, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 6)
    cv2.putText(frame, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 3)


def _caption(frame, msg):
    """Small text at the bottom center."""
    h, w = frame.shape[:2]
    width = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 3)[0][0]
    _text(frame, msg, ((w - width) // 2, h - 30), 0.9, (255, 255, 255))


# ===================== the effects =====================
def _glitter(frame, age, box):
    h, w = frame.shape[:2]
    for i in range(70):
        x = int(_rnd(i, 1) * w)
        y = int((age * (70 + _rnd(i, 2) * 140) + _rnd(i, 3) * h) % h)
        size = 3 + int(_rnd(i, 4) * 5)
        color = _rainbow(_rnd(i, 5))
        if int(age * 4 + i) % 3:                         # twinkle
            cv2.line(frame, (x - size, y), (x + size, y), color, 2)
            cv2.line(frame, (x, y - size), (x, y + size), color, 2)


def _confetti(frame, age, box):
    h, w = frame.shape[:2]
    for i in range(60):
        x = int(_rnd(i, 1) * w)
        y = int((age * (120 + _rnd(i, 2) * 160) + _rnd(i, 3) * h) % h)
        s = 4 + int(_rnd(i, 4) * 5)
        cv2.rectangle(frame, (x, y), (x + s * 2, y + s), _rainbow(_rnd(i, 5)), -1)


def _fire(frame, age, box, blue=False):
    x, y, bw, bh = box
    for i in range(45):
        t = (age * 1.6 + _rnd(i, 3)) % 1                 # 0 = bottom of flame, 1 = top
        fx = int(x + _rnd(i, 1) * bw)
        fy = int(y + 25 - t * bh * 0.95)
        radius = int((1 - t) * 20) + 3
        color = (255, int(120 + 100 * t), int(40 + 60 * t)) if blue else (0, int(60 + 170 * t), 255)
        cv2.circle(frame, (fx, fy), radius, color, -1)


def _fade(frame, age, box):
    """Invisibility: the face slowly blurs away."""
    x, y, bw, bh = box
    x0, y0 = max(x - 20, 0), max(y - 30, 0)
    x1, y1 = min(x + bw + 20, frame.shape[1]), min(y + bh + 40, frame.shape[0])
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return
    blurred = cv2.GaussianBlur(roi, (0, 0), 25)
    a = min(age / 1.5, 1) * 0.92
    frame[y0:y1, x0:x1] = cv2.addWeighted(blurred, a, roi, 1 - a, 0)
    _caption(frame, "Where did you go?")


def _jump(frame, age, box, word):
    """The whole screen jumps once per second, with a word popping up."""
    if age % 1.0 < 0.2:
        dy = int(-30 * math.sin((age % 1.0) / 0.2 * math.pi))
        shift = np.float32([[1, 0, 0], [0, 1, dy]])
        frame[:] = cv2.warpAffine(frame, shift, (frame.shape[1], frame.shape[0]),
                                  borderMode=cv2.BORDER_REPLICATE)
        x, y, bw, bh = box
        _text(frame, word, (x, max(y - 10, 45)), 1.6, (0, 255, 255))


def _wings(frame, age, box):
    x, y, bw, bh = box
    sx, sy = x + bw // 2, y + int(bh * 1.0)              # shoulders
    for side in (-1, 1):
        for k in range(6):
            theta = math.radians(-10 - k * 14 + math.sin(age * 7) * 10)   # flapping
            length = 170 - k * 12
            dx, dy = side * math.cos(theta), math.sin(theta)
            cen = (int(sx + side * bw * 0.5 + dx * length / 2), int(sy + dy * length / 2))
            angle = math.degrees(math.atan2(dy, dx))
            cv2.ellipse(frame, cen, (length // 2, 14), angle, 0, 360, _rainbow(k / 6), -1)
    _caption(frame, "You can almost fly!")


def _slime(frame, age, box):
    h, w = frame.shape[:2]
    _tint(frame, (30, 110, 40), min(age / 3, 1) * 0.25)
    for i in range(16):
        x = int((i + 0.5) * w / 16 + (_rnd(i, 1) - 0.5) * 20)
        length = int(min(age * (40 + _rnd(i, 2) * 60), h * 0.75))
        cv2.line(frame, (x, 0), (x, length), (40, 170, 60), 16)
        cv2.circle(frame, (x, length), 12, (40, 170, 60), -1)
    _caption(frame, "Ewww... sludge!")


def _smoke(frame, age, box):
    x, y, bw, bh = box
    layer = frame.copy()
    for i in range(24):
        t = (age * 0.5 + _rnd(i, 3)) % 1
        px = int(x + _rnd(i, 1) * bw + math.sin(age * 2 + i) * 10)
        py = int(y + bh - t * bh * 1.8)
        cv2.circle(layer, (px, py), int(10 + t * 30), (150, 150, 150), -1)
    cv2.addWeighted(layer, 0.5, frame, 0.5, 0, frame)
    _caption(frame, "Cough cough...")


def _sunrise(frame, age, box):
    x, y, bw, bh = box
    cx, cy = x + bw // 2, y + bh // 2
    layer = frame.copy()
    cv2.circle(layer, (cx, cy), int(bh * 0.9 + 8 * math.sin(age * 4)), (60, 200, 255), -1)
    cv2.addWeighted(layer, 0.3, frame, 0.7, 0, frame)
    for i in range(14):                                  # spinning rays
        a = math.radians(i * 360 / 14 + age * 25)
        p1 = (int(cx + math.cos(a) * bh * 0.95), int(cy + math.sin(a) * bh * 0.95))
        p2 = (int(cx + math.cos(a) * bh * 1.5), int(cy + math.sin(a) * bh * 1.5))
        cv2.line(frame, p1, p2, (60, 220, 255), 4)


def _disco(frame, age, box):
    _tint(frame, _rainbow(age * 0.6), 0.22)


def _ribbit(frame, age, box):
    x, y, bw, bh = box
    _tint(frame, (40, 160, 40), 0.12)
    r = max(int(bw * 0.14), 10)
    for fx in (x + bw * 0.25, x + bw * 0.75):            # frog eyes on top of the head
        c = (int(fx), int(y - r * 0.3))
        cv2.circle(frame, c, r, (60, 200, 70), -1)
        cv2.circle(frame, c, r, (20, 100, 20), 2)
        cv2.circle(frame, c, int(r * 0.6), (255, 255, 255), -1)
        cv2.circle(frame, (c[0], c[1] + 2), int(r * 0.3), (0, 0, 0), -1)
    if int(age * 2) % 2 == 0:
        _text(frame, "RIBBIT!", (x, max(y - r * 2 - 10, 45)), 1.0, (80, 255, 120))


_FUNCS = {
    "glitter": _glitter, "confetti": _confetti, "fire": _fire, "fade": _fade,
    "icefire": lambda f, a, b: _fire(f, a, b, blue=True),
    "hiccup": lambda f, a, b: _jump(f, a, b, "HIC!"),
    "hop": lambda f, a, b: _jump(f, a, b, "BOING!"),
    "wings": _wings, "slime": _slime, "smoke": _smoke, "sunrise": _sunrise,
    "disco": _disco, "ribbit": _ribbit,
}


def draw_effects(frame, kinds, age, face_box=None):
    """Paint every effect in `kinds` on the frame. age = seconds since the effect began."""
    h, w = frame.shape[:2]
    box = face_box if face_box is not None else (w // 2 - 80, h // 3, 160, 200)
    for kind in kinds:
        func = _FUNCS.get(kind)
        if func:
            func(frame, age, box)


if __name__ == "__main__":
    import time

    from face_tracker import get_face_and_mood

    names = list(POTION_EFFECTS)
    index, start = 0, time.time()
    cap = cv2.VideoCapture(0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        box, _ = get_face_and_mood(frame)
        draw_effects(frame, POTION_EFFECTS[names[index]], time.time() - start, box)
        cv2.putText(frame, f"{names[index]}  (N = next)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Effects test (Q = quit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("n"):
            index, start = (index + 1) % len(names), time.time()
    cap.release()
    cv2.destroyAllWindows()
