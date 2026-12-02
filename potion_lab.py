"""
POTION BREWING LAB  -  ITE 3 Final Project  (main game file)
Group members: (put your names here)

Pitch: When the user scans ingredient cards, keeps the right face,
and stirs with their hand, our program brews a potion.

Files (keep them in the same folder):
    potion_lab.py   - game states, visuals, recipes (this file)
    qr_scanner.py   - QR codes
    face_tracker.py - face + mood
    hand_tracker.py - fingertip + stirring
    effects.py      - live potion effects on your face

Needs: pip install "opencv-python<5" numpy
Keys: SPACE = start / skip effect, R = reset, Q = quit, F = full screen on/off,
      B = test the BOOM, E = test the potion effects (press again for the next one)
"""
import math
import random
import time
from collections import Counter

import cv2
import numpy as np

from face_tracker import get_face_and_mood
from hand_tracker import StirTracker, get_fingertip
from effects import POTION_EFFECTS, draw_effects
from qr_scanner import read_qr

# ===================== SETTINGS (tweak these) =====================
INGREDIENTS = ["Dragon Scale", "Moon Dust", "Frog Toe", "Glitter",
               "Mystery Sock", "Phoenix Feather"]   # text inside your QR codes
RESET_CARD = "RESET"
CIRCLES_NEEDED = 2          # full stirs to finish brewing (raise for a harder game)
MAX_INGREDIENTS = 3
BOOM_HOLD_SECONDS = 1.5     # how long a surprised face is held before the potion explodes
ORDER_SECONDS = 60          # time to serve each customer
EFFECT_SECONDS = 7          # how long the potion effect plays on your face
CUSTOMERS = ["Wizard Bob", "Princess Pickle", "Captain Sock", "Grandma Gizmo",
             "Sir Hiccup", "Professor Bubbles"]
MOOD_WORDS = {"happy": "smile", "neutral": "calm face"}

# frozenset of ingredients -> (potion name, joke, required mood: "happy", "neutral" or None)
# A recipe works if you scanned AT LEAST its ingredients (extra cards are fine).
# 3-ingredient recipes win over 2-ingredient ones.
RECIPES = {
    frozenset(["Dragon Scale", "Moon Dust"]): ("Potion of Night Fire", "Your sneeze is now a flame.", "neutral"),
    frozenset(["Dragon Scale", "Frog Toe"]): ("Potion of Hot Ribbit", "Croaking with smoke.", "happy"),
    frozenset(["Dragon Scale", "Glitter"]): ("Potion of Disco Dragon", "You sparkle AND roar.", "happy"),
    frozenset(["Dragon Scale", "Mystery Sock"]): ("Potion of Smelly Smoke", "Do not ask whose sock.", "neutral"),
    frozenset(["Dragon Scale", "Phoenix Feather"]): ("Potion of Fire Resistance", "Do not test it.", "neutral"),
    frozenset(["Moon Dust", "Frog Toe"]): ("Potion of Midnight Hops", "You jump 3 meters. Once.", "happy"),
    frozenset(["Moon Dust", "Glitter"]): ("Potion of Sparkle Hair", "You shine bright now.", "happy"),
    frozenset(["Moon Dust", "Mystery Sock"]): ("Potion of Invisibility Soda", "Only your socks remain visible.", "neutral"),
    frozenset(["Moon Dust", "Phoenix Feather"]): ("Potion of Sunrise Glow", "You wake up at 5 AM.", "neutral"),
    frozenset(["Frog Toe", "Glitter"]): ("Potion of Shiny Frog Voice", "Ribbit... but fabulous.", "happy"),
    frozenset(["Frog Toe", "Mystery Sock"]): ("Potion of Extreme Hiccups", "Hic! Hic! Hic!", "neutral"),
    frozenset(["Frog Toe", "Phoenix Feather"]): ("Potion of Reborn Ribbit", "Back from the pond.", "neutral"),
    frozenset(["Glitter", "Mystery Sock"]): ("Potion of Fancy Feet", "Your socks are now fashion.", "happy"),
    frozenset(["Glitter", "Phoenix Feather"]): ("Potion of Rainbow Wings", "You almost fly.", "happy"),
    frozenset(["Mystery Sock", "Phoenix Feather"]): ("Potion of Smoky Socks", "Smells like a bonfire.", "neutral"),
    # bonus 3-ingredient recipes
    frozenset(["Moon Dust", "Glitter", "Phoenix Feather"]): ("Super Sparkle Sunrise", "The sun asks for your autograph.", "happy"),
    frozenset(["Frog Toe", "Mystery Sock", "Glitter"]): ("Legendary Hiccup Show", "Hiccups, but with confetti.", "happy"),
}

# Bottle color for each potion, in BGR order (blue, green, red). Add yours here!
POTION_COLORS = {
    "Potion of Night Fire": (40, 90, 230),
    "Potion of Hot Ribbit": (50, 220, 120),
    "Potion of Disco Dragon": (220, 60, 200),
    "Potion of Smelly Smoke": (90, 120, 90),
    "Potion of Fire Resistance": (240, 160, 40),
    "Potion of Midnight Hops": (160, 50, 60),
    "Potion of Sparkle Hair": (200, 120, 255),
    "Potion of Invisibility Soda": (230, 230, 170),
    "Potion of Sunrise Glow": (60, 170, 250),
    "Potion of Shiny Frog Voice": (130, 230, 60),
    "Potion of Extreme Hiccups": (230, 200, 60),
    "Potion of Reborn Ribbit": (60, 140, 60),
    "Potion of Fancy Feet": (180, 100, 240),
    "Potion of Rainbow Wings": (60, 230, 250),
    "Potion of Smoky Socks": (110, 110, 130),
    "Super Sparkle Sunrise": (80, 200, 255),
    "Legendary Hiccup Show": (250, 120, 200),
}
SLUDGE_COLOR = (40, 100, 60)    # failed brew = green gloop


WINDOW = "Potion Brewing Lab"


def fit_to_window(frame):
    """Scale the picture to fill the window without stretching it (black bars if the shape differs)."""
    try:
        _, _, win_w, win_h = cv2.getWindowImageRect(WINDOW)
    except cv2.error:
        return frame
    if win_w <= 0 or win_h <= 0:
        return frame
    h, w = frame.shape[:2]
    scale = min(win_w / w, win_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    canvas = np.zeros((win_h, win_w, 3), np.uint8)
    x0, y0 = (win_w - new_w) // 2, (win_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = cv2.resize(frame, (new_w, new_h))
    return canvas


# ===================== VISUALS (member 4) =====================
def text(frame, msg, pos, scale=0.8, color=(255, 255, 255)):
    cv2.putText(frame, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(frame, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def text_center(frame, msg, y, scale=0.8, color=(255, 255, 255)):
    """Draw text centered horizontally at height y."""
    max_width = frame.shape[1] - 40
    while cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] > max_width and scale > 0.3:
        scale -= 0.05                                            # shrink long text to fit
    width = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0]
    text(frame, msg, ((frame.shape[1] - width) // 2, y), scale, color)


def draw_landing(frame):
    """Landing page: dark overlay, title, how to play, start prompt."""
    h, w = frame.shape[:2]
    dark = frame.copy()
    cv2.rectangle(dark, (0, 0), (w, h), (40, 10, 60), -1)
    cv2.addWeighted(dark, 0.78, frame, 0.22, 0, frame)           # darken the camera view
    cv2.rectangle(frame, (20, 20), (w - 20, h - 20), (200, 120, 255), 3)

    text_center(frame, "POTION BREWING LAB", int(h * 0.20), 1.3, (0, 255, 255))
    text_center(frame, "Scan it. Smile at it. Stir it.", int(h * 0.28), 0.7, (255, 200, 255))

    text_center(frame, "HOW TO PLAY", int(h * 0.42), 0.8, (0, 220, 120))
    steps = ["1. Read the customer's ORDER (bottom of screen)",
             "2. Scan the ingredient cards it needs",
             "3. Smile or stay calm, then stir the air with a finger",
             "4. A shocked face makes the potion go BOOM!",
             "5. Scan RESET for the next customer"]
    for i, step in enumerate(steps):
        text_center(frame, step, int(h * 0.52) + i * int(h * 0.075), 0.6)

    if int(time.time() * 2) % 2 == 0:                            # blinking prompt
        text_center(frame, "Press SPACE to start", int(h * 0.90), 0.9, (0, 255, 255))


def draw_potion(frame, c, color, sparkle=False):
    """Draw an animated potion bottle at c = (x, y) filled with `color`.
    sparkle=True adds twinkling stars (used for happy potions)."""
    x, y = c
    t = time.time()
    glass = (235, 235, 235)
    cv2.rectangle(frame, (x - 14, y - 95), (x + 14, y - 35), glass, -1)      # neck
    cv2.circle(frame, (x, y), 50, glass, -1)                                 # glass body
    cv2.circle(frame, (x, y + 4), 42, color, -1)                             # liquid
    cv2.rectangle(frame, (x - 9, y - 70), (x + 9, y - 35), color, -1)        # liquid in neck
    cv2.rectangle(frame, (x - 18, y - 112), (x + 18, y - 95), (60, 100, 150), -1)  # cork
    for i in range(4):                                                       # bubbles floating up
        phase = (t * 0.7 + i * 0.25) % 1
        bx = int(x + (i - 1.5) * 14 + math.sin(t * 3 + i) * 5)
        by = int(y + 20 - phase * 150)
        cv2.circle(frame, (bx, by), 5 - i % 2 * 2, (255, 255, 255), -1)
    if sparkle:                                                              # twinkling stars
        for i, (dx, dy) in enumerate(((-75, -60), (70, -20), (-60, 30))):
            if int(t * 3 + i) % 2 == 0:
                sx, sy = x + dx, y + dy
                cv2.line(frame, (sx - 9, sy), (sx + 9, sy), (0, 255, 255), 3)
                cv2.line(frame, (sx, sy - 9), (sx, sy + 9), (0, 255, 255), 3)


def make_particles():
    """Sparks for the explosion: random direction, speed, size and fire color."""
    colors = [(0, 60, 255), (0, 140, 255), (0, 220, 255), (255, 255, 255)]
    return [{"angle": random.uniform(0, 2 * math.pi), "speed": random.uniform(120, 420),
             "size": random.randint(5, 13), "color": random.choice(colors)} for _ in range(70)]


def draw_boom(frame, origin, age, brewer, particles):
    """Explosion animation. `age` = seconds since the BOOM started."""
    h, w = frame.shape[:2]
    ox, oy = origin
    fire = frame.copy()                                          # growing fireball
    radius = int(40 + 200 * min(age / 0.5, 1))
    cv2.circle(fire, (ox, oy), radius, (0, 120, 255), -1)
    cv2.circle(fire, (ox, oy), int(radius * 0.6), (0, 220, 255), -1)
    alpha = max(0.0, 0.85 - age * 0.45)
    cv2.addWeighted(fire, alpha, frame, 1 - alpha, 0, frame)
    if age < 0.25:                                               # white flash
        white = np.full_like(frame, 255)
        a = 0.8 * (1 - age / 0.25)
        cv2.addWeighted(white, a, frame, 1 - a, 0, frame)
    if age < 2.8:                                                # flying sparks
        for p in particles:
            px = int(ox + math.cos(p["angle"]) * p["speed"] * age)
            py = int(oy + math.sin(p["angle"]) * p["speed"] * age + 250 * age * age)
            cv2.circle(frame, (px, py), int(p["size"] * max(0.2, 1 - age / 2.5)), p["color"], -1)
    if age > 0.1:
        text_center(frame, "BOOM!", int(h * 0.30), 2.5, (0, 0, 255))
    if age > 1.0:
        who = f", {brewer}" if brewer else ""
        text_center(frame, f"Your potion exploded{who}!", int(h * 0.50), 0.8)
        text_center(frame, "Scan RESET card (or press R) to try again", h - 30, 0.6)


def draw_cauldron(frame, center, progress):
    cv2.circle(frame, center, 90, (60, 60, 60), -1)
    cv2.circle(frame, center, 90, (200, 200, 200), 3)
    cv2.circle(frame, center, int(20 + 60 * min(progress, 1)), (0, 200, 120), -1)


# ===================== GAME LOGIC =====================
def make_potion(ingredients, moods):
    dominant = Counter(moods).most_common(1)[0][0] if moods else "neutral"
    have = set(ingredients)
    matches = [(key, val) for key, val in RECIPES.items() if key <= have]
    if not matches:
        return "Failed Sludge", "No recipe uses these cards.", SLUDGE_COLOR
    key, (name, joke, need) = max(matches, key=lambda m: len(m[0]))   # biggest recipe wins
    if need and dominant != need:
        return "Failed Sludge", f"This potion needed a {need} brewer. Try again!", SLUDGE_COLOR
    return name, joke, POTION_COLORS.get(name, (200, 80, 255))


def new_order():
    """A random customer who wants one of the potions."""
    key, (potion, joke, need) = random.choice(list(RECIPES.items()))
    return {"customer": random.choice(CUSTOMERS), "potion": potion,
            "ingredients": sorted(key), "mood": need, "deadline": time.time() + ORDER_SECONDS}


def judge_order(potion_name, order):
    """Compare the brewed potion with the order. Returns (message, points)."""
    left = max(0, int(order["deadline"] - time.time()))
    if potion_name == order["potion"]:
        points = 10 + left // 6                       # faster = more points
        return f"ORDER COMPLETE! +{points} points", points
    if potion_name == "Failed Sludge":
        return f"{order['customer']} is disgusted. No points.", 0
    wanted = order["potion"].replace("Potion of ", "")
    return f"Wrong potion! {order['customer']} wanted {wanted}.", 0


def draw_order(frame, order, score):
    """Show the customer's order, the hint, the time left and the score."""
    h, w = frame.shape[:2]
    left = max(0, int(order["deadline"] - time.time()))
    short = order["potion"].replace("Potion of ", "")
    need = " + ".join(order["ingredients"]) + "  |  " + MOOD_WORDS.get(order["mood"], "any face")
    text(frame, f"Time: {left}s    Score: {score}", (20, h - 125), 0.6,
         (0, 0, 255) if left <= 10 else (255, 255, 255))
    text(frame, f"ORDER: {order['customer']} wants {short}", (20, h - 100), 0.6, (0, 255, 255))
    text(frame, f"Needs: {need}", (20, h - 75), 0.5)


def main():
    cap = cv2.VideoCapture(0)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    fullscreen = True
    state = "LANDING"                  # LANDING -> TITLE -> GATHER -> BREW -> RESULT
    ingredients, moods = [], []
    message, message_until = "", 0
    stir = None
    result = None
    brewer = ""                        # name from the scanned ID card (kept on screen only)
    last_scan = time.time()            # when the last ingredient was added
    surprised_since = None             # when the current surprised face started
    boom_start, particles = 0, []      # explosion timing and sparks
    score = 0                          # points from served customers
    verdict, points = "", 0            # message about the last order
    effect_start, test_index = 0, 0    # potion effect timing, and the E-key test counter
    order = new_order()                # the current customer

    def reset():
        nonlocal state, ingredients, moods, stir, result, surprised_since, particles, order
        state, ingredients, moods, stir, result = "TITLE", [], [], None, None
        surprised_since, particles = None, []
        order = new_order()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        if frame.shape[0] != 480:                      # work at 480 px high on any camera
            frame = cv2.resize(frame, (int(frame.shape[1] * 480 / frame.shape[0]), 480))
        h, w = frame.shape[:2]
        center = (w // 2, h // 2 + 80)
        if stir is None:
            stir = StirTracker(center)

        # --- read the three inputs ---
        face_box, mood = get_face_and_mood(frame)
        code = read_qr(frame)
        tip = get_fingertip(frame, face_box)

        # --- reset card works in any state ---
        if code == RESET_CARD:
            reset()
            stir = StirTracker(center)

        # --- state machine ---
        if state == "LANDING":
            draw_landing(frame)                  # SPACE key (below) moves on to TITLE

        elif state == "TITLE":
            text(frame, "POTION BREWING LAB", (w // 2 - 190, 60), 1.1, (0, 255, 255))
            text(frame, "Show your face to begin", (w // 2 - 150, 110))
            if face_box is not None:
                state = "GATHER"
                order["deadline"] = time.time() + ORDER_SECONDS

        elif state == "GATHER":
            text(frame, f"Scan ingredient cards ({len(ingredients)}/{MAX_INGREDIENTS})", (20, 40))
            text(frame, ", ".join(ingredients) or "(empty cauldron)", (20, 80), 0.7)
            text(frame, f"Brewer: {brewer}" if brewer else "Scan your ID card to log in (optional)",
                 (20, 115), 0.6, (0, 255, 255))
            if code.startswith("ID|"):                       # ID card: ID|number|name
                parts = code.split("|")
                brewer = parts[2] if len(parts) >= 3 else "Brewer"
                message, message_until = f"Welcome, Master Brewer {brewer}!", time.time() + 2
            elif code in INGREDIENTS and code not in ingredients:
                ingredients.append(code)
                last_scan = time.time()
            elif code and code not in INGREDIENTS and code != RESET_CARD:
                message, message_until = "That's not an ingredient... that's a coupon?", time.time() + 2
            elif code in ingredients:
                message, message_until = f"Too much {code}!", time.time() + 2
            if len(ingredients) == 2:
                wait = max(0, 4 - int(time.time() - last_scan))
                text(frame, f"Add a 3rd card, or brewing starts in {wait}s", (20, 150), 0.6, (0, 255, 0))
            if len(ingredients) >= MAX_INGREDIENTS or (len(ingredients) >= 2 and time.time() - last_scan > 4):
                state = "BREW"

        elif state == "BREW":
            draw_cauldron(frame, center, stir.circles / CIRCLES_NEEDED)
            if face_box is None:
                text(frame, "The cauldron is lonely... show your face", (20, 40), 0.7, (0, 0, 255))
                stir.pause()
            elif tip is None:
                text(frame, "Stir with your hand!", (20, 40))
                stir.pause()
            else:
                cv2.circle(frame, tip, 12, (0, 255, 255), -1)
                stir.update(tip)
                moods.append(mood)
                text(frame, f"Stirring {stir.circles:.1f}/{CIRCLES_NEEDED}   mood: {mood}", (20, 40))
            if mood == "surprised":                      # surprised face held too long = BOOM
                if surprised_since is None:
                    surprised_since = time.time()
                left = BOOM_HOLD_SECONDS - (time.time() - surprised_since)
                text_center(frame, f"Too surprised! BOOM in {max(left, 0):.1f}s", 150, 0.8, (0, 0, 255))
                if left <= 0:
                    state, boom_start, particles = "BOOM", time.time(), make_particles()
            else:
                surprised_since = None
            if state == "BREW" and stir.circles >= CIRCLES_NEEDED:
                result = make_potion(ingredients, moods)
                verdict, points = judge_order(result[0], order)
                score += points
                state, effect_start = "EFFECT", time.time()

        elif state == "EFFECT":                                   # the payoff: potion effect on your face
            age = time.time() - effect_start
            draw_effects(frame, POTION_EFFECTS.get(result[0], ["glitter"]), age, face_box)
            band = frame.copy()
            cv2.rectangle(band, (0, 0), (w, 65), (0, 0, 0), -1)
            cv2.addWeighted(band, 0.5, frame, 0.5, 0, frame)
            text_center(frame, result[0], 42, 0.9, (0, 255, 255))
            if age > EFFECT_SECONDS:
                state = "RESULT"

        elif state == "RESULT":
            name, joke, color = result
            panel = frame.copy()                                  # dark banner behind the text
            cv2.rectangle(panel, (0, 0), (w, 200), (0, 0, 0), -1)
            cv2.addWeighted(panel, 0.55, frame, 0.45, 0, frame)
            text_center(frame, name, 50, 1.0, (0, 255, 255))
            text_center(frame, joke, 90, 0.7)
            text_center(frame, verdict, 130, 0.8, (0, 255, 0) if points > 0 else (0, 120, 255))
            who = f"Brewed by {brewer}    " if brewer else ""
            text_center(frame, f"{who}Score: {score}", 170, 0.6, (0, 255, 255))
            happy_potion = any(v[0] == name and v[2] == "happy" for v in RECIPES.values())
            draw_potion(frame, (w - 90, h - 75), color, sparkle=happy_potion)
            text(frame, "Scan RESET card (or press R) for the next customer", (20, h - 20), 0.6)

        elif state == "BOOM":
            draw_boom(frame, center, time.time() - boom_start, brewer, particles)

        if state in ("GATHER", "BREW"):                           # order on screen; customer leaves if too slow
            draw_order(frame, order, score)
            if time.time() > order["deadline"]:
                result = ("Customer left!", f"{order['customer']} got tired of waiting.", SLUDGE_COLOR)
                verdict, points = "TIME'S UP! No points.", 0
                state = "RESULT"

        # --- shared overlays ---
        if face_box is not None and state not in ("LANDING", "EFFECT"):
            x, y, fw, fh = face_box
            cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
        if time.time() < message_until:
            text(frame, message, (20, h - 50), 0.8, (0, 200, 255))

        if state == "BOOM" and time.time() - boom_start < 1.0:     # screen shake
            shake = np.float32([[1, 0, random.randint(-14, 14)], [0, 1, random.randint(-14, 14)]])
            frame = cv2.warpAffine(frame, shake, (w, h))
        cv2.imshow(WINDOW, fit_to_window(frame))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == 32 and state == "LANDING":      # SPACE
            state = "TITLE"
        elif key == 32 and state == "EFFECT":     # SPACE skips the effect
            state = "RESULT"
        if key == ord("e") and state != "LANDING":            # test key: cycle through potion effects
            names = list(POTION_EFFECTS)
            test_index = (test_index + 1) % len(names)
            result = (names[test_index], "Effect test", POTION_COLORS.get(names[test_index], SLUDGE_COLOR))
            verdict, points = "", 0
            state, effect_start = "EFFECT", time.time()
        if key == ord("f"):                       # F = full screen on / off
            fullscreen = not fullscreen
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        if key == ord("b") and state in ("GATHER", "BREW"):   # test key for the explosion
            state, boom_start, particles = "BOOM", time.time(), make_particles()
        if key == ord("r"):
            reset()
            stir = StirTracker(center)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
