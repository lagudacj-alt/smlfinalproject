"""
hand_tracker.py  -  Hand + stirring part of the Potion Brewing Lab
Owner: (member name)

Test this file alone:  python hand_tracker.py
(shows a second window with the skin mask so you can tune the colors)
"""
import math
from collections import deque

import cv2
import numpy as np

# HSV range for skin. Lighting changes this a lot, so adjust if the hand is missed.
SKIN_LOW = np.array([0, 30, 50], dtype=np.uint8)
SKIN_HIGH = np.array([25, 255, 255], dtype=np.uint8)
MIN_HAND_AREA = 3000   # blobs smaller than this are ignored


def skin_mask(frame, face_box=None):
    """Black-and-white picture: white = skin-colored pixels."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (7, 7), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, SKIN_LOW, SKIN_HIGH)
    if face_box is not None:               # hide the face so it is not seen as a hand
        x, y, w, h = face_box
        cv2.rectangle(mask, (x - 20, y - 40), (x + w + 20, y + h + 120), 0, -1)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def get_fingertip(frame, face_box=None):
    """Return (x, y) of the fingertip (top of the biggest skin blob) or None."""
    contours, _ = cv2.findContours(skin_mask(frame, face_box),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < MIN_HAND_AREA:
        return None
    top = min(biggest[:, 0, :], key=lambda p: p[1])
    return int(top[0]), int(top[1])


class StirTracker:
    """Counts stirring motion made by the fingertip ANYWHERE on the screen.
    Circles in either direction, and back-and-forth wiggles, all count.
    EASY MODE: lower MIN_RADIUS or MAX_JUMP makes it harder, raise them for easier."""

    MIN_RADIUS = 12      # pixels: movements smaller than this are ignored (hand shake)
    MAX_JUMP = 1.8       # radians per frame: bigger jumps are treated as noise

    def __init__(self, center=None):
        self.center = center
        self.points = deque(maxlen=15)     # recent fingertip positions
        self.recent = deque(maxlen=3)      # for smoothing shaky detection
        self.last_angle = None
        self.total = 0.0                   # total angle moved (radians)

    def update(self, tip):
        self.recent.append(tip)
        sx = sum(p[0] for p in self.recent) / len(self.recent)
        sy = sum(p[1] for p in self.recent) / len(self.recent)
        self.points.append((sx, sy))
        if len(self.points) < 6:
            return
        cx = sum(p[0] for p in self.points) / len(self.points)
        cy = sum(p[1] for p in self.points) / len(self.points)
        self.center = (int(cx), int(cy))
        if math.hypot(sx - cx, sy - cy) < self.MIN_RADIUS:
            self.last_angle = None
            return
        angle = math.atan2(sy - cy, sx - cx)
        if self.last_angle is not None:
            d = (angle - self.last_angle + math.pi) % (2 * math.pi) - math.pi
            if abs(d) < self.MAX_JUMP:
                self.total += abs(d)       # any direction counts
        self.last_angle = angle

    def pause(self):
        self.points.clear()                # hand left the frame
        self.recent.clear()
        self.last_angle = None

    @property
    def circles(self):
        return self.total / (2 * math.pi)


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    stir = StirTracker()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        cv2.imshow("Skin mask (white = detected skin)", skin_mask(frame))
        tip = get_fingertip(frame)
        if tip:
            cv2.circle(frame, tip, 12, (0, 255, 255), -1)
            stir.update(tip)
        else:
            stir.pause()
        cv2.putText(frame, f"Circles: {stir.circles:.1f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Hand test (press Q)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
