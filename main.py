import cv2
import os
import ollama
import threading
from threading import Lock
from ultralytics import YOLO
import time
import requests
import numpy as np

# --- CONFIGURATION ---
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
MODEL_NAME = "moondream"  # Ensure you ran 'ollama pull moondream'

# Load credentials from env file — never hardcode secrets in source
TELEGRAM_BOT_TOKEN = ""
TELEGRAM_CHAT_ID = ""
RTSP_URL = ""
with open("telegram.env", "r") as f:
    for line in f:
        if line.startswith("TELEGRAM_BOT_TOKEN="):
            TELEGRAM_BOT_TOKEN = line.split("=", 1)[1].strip()
        elif line.startswith("TELEGRAM_CHAT_ID="):
            TELEGRAM_CHAT_ID = line.split("=", 1)[1].strip()
        elif line.startswith("RTSP_URL="):
            RTSP_URL = line.split("=", 1)[1].strip()

if not RTSP_URL:
    raise RuntimeError("RTSP_URL not set in telegram.env")
if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
    raise RuntimeError("Telegram credentials not set in telegram.env")

DRIVEWAY_POLYGON = [
    (757, 400),
    (831, 413),
    (1143, 547),
    (1526, 677),
    (1494, 1076),
    (782, 1078),
    (757, 400),
]
YOLO_MODEL_PATH = "yolov8n.pt"  # Path to YOLO model
person_class_id = 0  # COCO class ID for person
PERSON_CONFIDENCE_THRESHOLD = 0.55  # Minimum YOLO confidence to count as a person (0–1)
MOTION_THRESHOLD = 0.05  # Fraction of bounding box pixels that must be moving (0–1)
# Static objects (mailbox, post, etc.) score near 0 and are ignored
model = YOLO(YOLO_MODEL_PATH)
model.verbose = False  # Suppress YOLO logs
latest_narration = "Initializing AI..."
is_processing = False
last_alert_time = 0
ALERT_COOLDOWN = 5  # seconds
RECONNECT_DELAY = 5  # seconds between reconnection attempts

# Locks for thread-safe access to shared mutable state
_state_lock = Lock()  # guards is_processing, last_alert_time
_narration_lock = Lock()  # guards latest_narration

# Background subtractor — learns the static scene over time, flags moving pixels
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=500, varThreshold=50, detectShadows=False
)

# Video capture settings
cap = cv2.VideoCapture(RTSP_URL)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
WINDOW_NAME = "Tapo Stream"
MAX_MAIN_LOOP_FPS = 15
MIN_LOOP_TIME = 1.0 / MAX_MAIN_LOOP_FPS
last_ai_update = time.time()
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)


def background_narrator(frame, fg_mask):
    """The 'Brain' thread: Talks to Ollama without freezing the video."""
    global latest_narration, is_processing, last_alert_time
    try:
        # Draw ROI polygon on frame
        cv2.polylines(
            frame,
            [np.array(DRIVEWAY_POLYGON, np.int32)],
            isClosed=True,
            color=(0, 0, 255),
            thickness=3,
        )
        # YOLO person detection — suppress verbose output, use stride-safe resolution
        imgsz = (1920, 1088)  # 1088 is a multiple of 32
        results = model(frame, imgsz=imgsz, verbose=False)
        detected = False
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                class_name = (
                    model.names[cls_id] if hasattr(model, "names") else str(cls_id)
                )
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                label = f"{class_name} {conf:.2f}"
                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )
                if cls_id == person_class_id and conf >= PERSON_CONFIDENCE_THRESHOLD:
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    box_area = max((y2 - y1) * (x2 - x1), 1)
                    motion_ratio = np.count_nonzero(fg_mask[y1:y2, x1:x2]) / box_area
                    print(
                        f"Person detected: conf={conf:.2f}, center=({cx},{cy}), motion={motion_ratio:.3f}"
                    )
                    if motion_ratio < MOTION_THRESHOLD:
                        print(
                            f"  -> Skipped: motion too low ({motion_ratio:.3f} < {MOTION_THRESHOLD})"
                        )
                        continue
                    in_roi = (
                        cv2.pointPolygonTest(
                            np.array(DRIVEWAY_POLYGON, np.int32), (cx, cy), False
                        )
                        >= 0
                    )
                    if in_roi:
                        print("  -> Inside driveway polygon, triggering alert")
                        detected = True
                    else:
                        print("  -> Skipped: outside driveway polygon")
        if detected:
            current_time = time.time()
            # Thread-safe cooldown check — bail out early if still within cooldown
            with _state_lock:
                if current_time - last_alert_time <= ALERT_COOLDOWN:
                    return
                last_alert_time = current_time

            alert_path = "alert.jpg"
            cv2.imwrite(alert_path, frame)
            _, buffer = cv2.imencode(".jpg", frame)
            img_bytes = buffer.tobytes()

            narration = "No description available."
            try:
                response = ollama.generate(
                    model=MODEL_NAME,
                    prompt=(
                        "You are acting as a security guard for a rental car parked outside, monitoring for break-ins or suspicious activity. "
                        "Analyze the image and tell me if you see any people near the car, or anyone acting suspiciously. "
                        "If you see a person, describe their location and actions in one short sentence. If not, say 'No person detected.'"
                    ),
                    images=[img_bytes],
                )
                narration = response["response"]
            except Exception as e:
                narration = f"AI Error: {e}"

            with _narration_lock:
                latest_narration = narration

            try:
                url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
                with open(alert_path, "rb") as photo:
                    requests.post(
                        url,
                        data={
                            "chat_id": TELEGRAM_CHAT_ID,
                            "caption": narration,
                        },
                        files={"photo": photo},
                        timeout=15,  # prevent thread hanging on slow network
                    )
                print(f"Alert sent: {narration}")
            except Exception as e:
                print(f"Failed to send Telegram alert: {e}")
            finally:
                # Clean up the alert file regardless of send outcome
                try:
                    os.remove(alert_path)
                except OSError:
                    pass
        else:
            with _narration_lock:
                latest_narration = "No person detected."
    except Exception as e:
        with _narration_lock:
            latest_narration = f"AI Error: {e}"
    finally:
        with _state_lock:
            is_processing = False


print("Vibe Code Active. Video is smooth, AI is thinking in the background...")

try:
    while True:
        loop_start = time.time()
        success, frame = cap.read()
        if not success:
            print(f"Stream lost. Reconnecting in {RECONNECT_DELAY}s...")
            cap.release()
            time.sleep(RECONNECT_DELAY)
            cap = cv2.VideoCapture(RTSP_URL)
            continue

        # Trigger AI analysis every 2 seconds
        current_time = time.time()
        spawn_thread = False
        if current_time - last_ai_update > 2:
            with _state_lock:
                if not is_processing:
                    is_processing = True
                    spawn_thread = True
            if spawn_thread:
                last_ai_update = current_time
                # Apply background subtractor in the main thread (must see every frame)
                fg_mask = bg_subtractor.apply(frame)
                thread = threading.Thread(
                    target=background_narrator, args=(frame.copy(), fg_mask.copy())
                )
                thread.daemon = True  # Closes with main process
                thread.start()

        # Keep the background model updated on every frame, even when no thread is spawned
        if not spawn_thread:
            bg_subtractor.apply(frame)

        # Draw status and show the live frame
        with _narration_lock:
            caption = latest_narration
        cv2.putText(
            frame,
            caption,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            print("Exit requested.")
            break

        # Throttle the main loop so it doesn't consume 100% CPU.
        elapsed = time.time() - loop_start
        if elapsed < MIN_LOOP_TIME:
            time.sleep(MIN_LOOP_TIME - elapsed)

except KeyboardInterrupt:
    print("Shutting down...")
finally:
    cap.release()
    cv2.destroyAllWindows()
