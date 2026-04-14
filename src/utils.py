import os
import cv2
import csv
import numpy as np
from deepface import DeepFace
from datetime import datetime

# ═══════════════════════════════════════════════
#   UTILITY FUNCTIONS
#   Handles: face loading, recognition, logging
# ═══════════════════════════════════════════════


# ── CONFIGURATION ───────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KNOWN_FACES_DIR = os.path.join(BASE_DIR, 'known_faces')
ATTENDANCE_DIR  = os.path.join(BASE_DIR, 'attendance')
ATTENDANCE_FILE = os.path.join(ATTENDANCE_DIR, 'attendance.csv')
THRESHOLD        = 0.3    # similarity threshold
MODEL_NAME       = 'Facenet512'


UNKNOWN_FACES_DIR = os.path.join(BASE_DIR, 'unknown_faces')

# ── LOAD KNOWN FACES ────────────────────────────
def load_known_faces():
    """
    Load all face images from known_faces/ folder.
    Returns: list of names, list of image paths
    """
    known_names = []
    known_image_paths = []

    print("📂 Loading known faces...")

    for filename in os.listdir(KNOWN_FACES_DIR):
        if filename.endswith(('.png', '.jpg', '.jpeg')):
            # Extract name from filename
            # 'Ayush.png' → 'Ayush'
            name = os.path.splitext(filename)[0]
            path = os.path.join(KNOWN_FACES_DIR, filename)

            known_names.append(name)
            known_image_paths.append(path)
            print(f"  ✅ Loaded: {name}")

    print(f"\n👥 Total known faces: {len(known_names)}\n")
    return known_names, known_image_paths


# ── RECOGNIZE FACE ──────────────────────────────
def recognize_face(frame_path, known_names, known_image_paths):
    """
    Compare detected face against known faces.
    Returns: name if match found, 'Unknown' otherwise
    """
    for name, known_path in zip(known_names, known_image_paths):
        try:
            result = DeepFace.verify(
                img1_path=frame_path,
                img2_path=known_path,
                model_name=MODEL_NAME,
                enforce_detection=False  # don't crash if no face
            )

            # If verified AND distance is within threshold
            if result['verified'] and result['distance'] < THRESHOLD:
                return name, result['distance']

        except Exception:
            continue

    return 'Unknown', None

def save_unknown_face(frame, x, y, w, h):
    """
    Save unknown face photo with timestamp.
    Creates unknown_faces/ folder if not exists.
    """
    os.makedirs(UNKNOWN_FACES_DIR, exist_ok=True)

    # Timestamp as filename
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename  = f'unknown_{timestamp}.png'
    filepath  = os.path.join(UNKNOWN_FACES_DIR, filename)

    # Crop and save face region
    face_region = frame[y:y+h, x:x+w]
    cv2.imwrite(filepath, face_region)

    print(f"🚨 Unknown face saved: {filename}")
    return filepath

# ── SETUP ATTENDANCE FILE ───────────────────────
def setup_attendance_file():
    """Create attendance CSV file with headers if not exists"""
    os.makedirs(ATTENDANCE_DIR, exist_ok=True)

    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Name', 'Date', 'Time', 'Status'])
        print(f"📄 Created attendance file: {ATTENDANCE_FILE}")


# ── LOG ATTENDANCE ──────────────────────────────
def log_attendance(name, already_marked):
    """
    Log attendance to CSV file.
    Prevents duplicate entries for same person same day.
    """
    if name == 'Unknown':
        return False

    # Get current date and time
    now = datetime.now()
    date = now.strftime('%Y-%m-%d')
    time = now.strftime('%H:%M:%S')

    # Check if already marked today
    if name in already_marked:
        return False  # skip duplicate

    # Write to CSV
    with open(ATTENDANCE_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([name, date, time, 'Present'])

    already_marked.add(name)
    print(f"✅ Marked present: {name} at {time}")
    return True


# ── DRAW ON FRAME ───────────────────────────────
def draw_on_frame(frame, x, y, w, h, name, distance):
    """Draw bounding box and name label on frame"""

    # Color based on recognition
    if name == 'Unknown':
        color = (0, 0, 255)    # Red for unknown
        label = 'Unknown'
    else:
        color = (0, 255, 0)    # Green for known
        label = f'{name}'

    # Main rectangle
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    # Corner accents
    draw_corners(frame, x, y, w, h, color)

    # Label background
    cv2.rectangle(frame, (x, y-40), (x+w, y), color, -1)

    # Name text
    cv2.putText(
        frame, label,
        (x+5, y-15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 255), 2
    )

    # Distance/confidence
    if distance:
        conf = f'{(1-distance)*100:.0f}% match'
        cv2.putText(
            frame, conf,
            (x+5, y-2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4, (255, 255, 255), 1
        )

    return frame


# ── DRAW CORNER ACCENTS ─────────────────────────
def draw_corners(frame, x, y, w, h, color):
    """Draw futuristic corner accents"""
    cl, ct = 20, 3

    cv2.line(frame, (x, y),     (x+cl, y),     color, ct)
    cv2.line(frame, (x, y),     (x, y+cl),     color, ct)
    cv2.line(frame, (x+w, y),   (x+w-cl, y),   color, ct)
    cv2.line(frame, (x+w, y),   (x+w, y+cl),   color, ct)
    cv2.line(frame, (x, y+h),   (x+cl, y+h),   color, ct)
    cv2.line(frame, (x, y+h),   (x, y+h-cl),   color, ct)
    cv2.line(frame, (x+w, y+h), (x+w-cl, y+h), color, ct)
    cv2.line(frame, (x+w, y+h), (x+w, y+h-cl), color, ct)