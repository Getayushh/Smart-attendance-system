import cv2
import time
import tempfile
import os
from utils import (
    load_known_faces,
    recognize_face,
    setup_attendance_file,
    log_attendance,
    draw_on_frame,
    save_unknown_face
)

# ═══════════════════════════════════════════════
#   SMART ATTENDANCE SYSTEM
#   Features: Detection + Recognition + Alert
# ═══════════════════════════════════════════════

# ── CONFIGURATION ───────────────────────────────
RECOGNITION_INTERVAL = 60
ALERT_DURATION       = 50   # frames to show alert

# ── GLOBAL ALERT STATE ──────────────────────────
alert_counter = 0


def main():
    global alert_counter

    # ── SETUP ───────────────────────────────────
    setup_attendance_file()
    known_names, known_paths = load_known_faces()

    if not known_names:
        print("❌ No faces in known_faces/ folder!")
        return

    # ── START WEBCAM ────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open webcam")
        return

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        'haarcascade_frontalface_default.xml'
    )

    # ── VARIABLES ───────────────────────────────
    already_marked   = set()
    frame_count      = 0
    prev_time        = 0
    current_name     = 'Scanning...'
    current_distance = None

    print("✅ Attendance System Started!")
    print("👉 Press Q to quit\n")

    # ── MAIN LOOP ────────────────────────────────
    while True:

        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # ── FPS ─────────────────────────────────
        curr_time = time.time()
        fps = int(1 / (curr_time - prev_time + 0.001))
        prev_time = curr_time

        # ── DETECT FACES ────────────────────────
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=8,
            minSize=(80, 80)
        )

        # ── RECOGNIZE EVERY N FRAMES ────────────
        if (frame_count % RECOGNITION_INTERVAL == 0
                and len(faces) > 0):

            (x, y, w, h) = faces[0]

            # Save face to temp file
            face_region = frame[y:y+h, x:x+w]
            tmp = tempfile.NamedTemporaryFile(
                suffix='.png', delete=False
            )
            tmp_path = tmp.name
            tmp.close()
            cv2.imwrite(tmp_path, face_region)

            # Recognize
            current_name, current_distance = recognize_face(
                tmp_path, known_names, known_paths
            )

            # ── UNKNOWN ALERT ────────────────────
            if current_name == 'Unknown':
                alert_counter = ALERT_DURATION
                save_unknown_face(frame, x, y, w, h)
                print("🚨 UNKNOWN PERSON DETECTED!")
            else:
                log_attendance(current_name, already_marked)

            # Cleanup
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

        # ── DRAW ON FACES ────────────────────────
        for (x, y, w, h) in faces:
            frame = draw_on_frame(
                frame, x, y, w, h,
                current_name,
                current_distance
            )

        # ── DRAW ALERT BANNER ────────────────────
        if alert_counter > 0:
            overlay = frame.copy()
            cv2.rectangle(
                overlay,
                (0, frame.shape[0]-80),
                (frame.shape[1], frame.shape[0]),
                (0, 0, 255),
                -1
            )
            cv2.addWeighted(
                overlay, 0.4,
                frame,   0.6,
                0, frame
            )
            cv2.putText(
                frame,
                'UNKNOWN PERSON DETECTED!',
                (10, frame.shape[0]-30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255,255,255), 2
            )
            alert_counter -= 1

        # ── DRAW STATS ───────────────────────────
        cv2.rectangle(frame, (0,0), (200,40), (0,0,0), -1)
        cv2.putText(
            frame, f'FPS: {fps}',
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (0,255,0), 2
        )

        cv2.rectangle(frame, (0,40), (280,80), (0,0,0), -1)
        cv2.putText(
            frame, f'Marked: {len(already_marked)}',
            (10, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (0,255,255), 2
        )

        # Marked names list
        y_pos = 100
        for marked_name in already_marked:
            cv2.putText(
                frame, f'✓ {marked_name}',
                (10, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0,255,0), 2
            )
            y_pos += 30

        # ── SHOW FRAME ───────────────────────────
        cv2.imshow('Smart Attendance System', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # ── CLEANUP ──────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "="*40)
    print("📊 ATTENDANCE SUMMARY")
    print("="*40)
    print(f"Total Present: {len(already_marked)}")
    for name in already_marked:
        print(f"  ✅ {name}")
    print(f"\n📄 Saved to: attendance/attendance.csv")
    print("="*40)


if __name__ == "__main__":
    main()