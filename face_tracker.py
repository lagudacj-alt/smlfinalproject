"""
face_tracker.py  -  Face + mood part of the Potion Brewing Lab
Owner: (member name)

Moods: 'happy' (smile), 'surprised' (mouth wide open), 'neutral', or 'none' (no face).

Test this file alone:  python face_tracker.py
(shows the mouth-open number so you can tune MOUTH_OPEN_RATIO)
"""
from collections import Counter, deque

import cv2
import numpy as np

# If 'surprised' never triggers, LOWER this number. If it triggers by accident, RAISE it.
MOUTH_OPEN_RATIO = 0.12

_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")
_mood_history = deque(maxlen=6)   # smoothing so the mood does not flicker
last_mouth_ratio = 0.0            # last measured value (for the test window)


def mouth_open_ratio(gray, box):
    """How much of the mouth area is dark (an open mouth is a dark hole).
    About 0.00-0.05 = closed, 0.12 or more = wide open."""
    x, y, w, h = box
    face = gray[y:y + h, x:x + w]
    mouth = face[int(h * 0.68):int(h * 0.95), int(w * 0.28):int(w * 0.72)]
    if mouth.size == 0:
        return 0.0
    dark_limit = np.mean(face) * 0.45          # 'dark' is relative to this face's brightness
    return float(np.count_nonzero(mouth < dark_limit)) / mouth.size


def get_face_and_mood(frame):
    """Return (face_box, mood).
    face_box is (x, y, w, h) or None if no face is seen."""
    global last_mouth_ratio
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    if len(faces) == 0:
        return None, "none"
    box = tuple(max(faces, key=lambda f: f[2] * f[3]))   # use the biggest face
    x, y, w, h = box

    last_mouth_ratio = mouth_open_ratio(gray, box)
    if last_mouth_ratio > MOUTH_OPEN_RATIO:
        raw = "surprised"
    else:
        lower_face = gray[y + h // 2: y + h, x: x + w]
        smiles = _smile_cascade.detectMultiScale(lower_face, 1.7, 25, minSize=(25, 25))
        raw = "happy" if len(smiles) > 0 else "neutral"

    _mood_history.append(raw)
    mood = Counter(_mood_history).most_common(1)[0][0]
    return box, mood


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        box, mood = get_face_and_mood(frame)
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            # show the mouth area that is measured
            cv2.rectangle(frame, (x + int(w * 0.28), y + int(h * 0.68)),
                          (x + int(w * 0.72), y + int(h * 0.95)), (255, 0, 255), 1)
        cv2.putText(frame, f"Mood: {mood}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Mouth ratio: {last_mouth_ratio:.2f} (surprised above {MOUTH_OPEN_RATIO})",
                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Face test (press Q)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
