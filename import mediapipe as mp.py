from re import match
import time
from pathlib import Path
from unittest import case
import cv2 as cv
import mediapipe as mp
import random
from screeninfo import get_monitors
#testing
#branding ----------------------------------------------------------------
trojan_blue = (242, 178, 2)
trojan_darkblue = (101,65,0)
trojan_darkgray = (83,79,77)
white = (255,255,255)
#filter out other signs---------------------------------------------------
RPS_signs = mp.tasks.components.processors.ClassifierOptions(
    category_allowlist=["Closed_Fist", "Open_Palm", "Victory", "Thumb_Up"],
    score_threshold=0.6,
)
#------------------------------------------------------------------------
hand_sign = {
    "Open_Palm": "Paper",
    "Closed_Fist": "Rock",
    "Victory": "Scissors",
    "Thumbs_Up": "Starting round",
}

def playRPS(thrown_sign):
    #none of this stuff is passed it just works lol
    x = w - margin_size + 10

    if thrown_sign not in hand_sign: 
        cv.putText(frame, "No throw!", (margin_size+titleW//2, 70), cv.FONT_HERSHEY_SIMPLEX, 2, white, 4)
        return

    bot_result = robotRPS()
    cv.putText(frame, f"Bot: {hand_sign[bot_result]}", (x, 80),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, white, 2)

    beats = {"Open_Palm": "Closed_Fist", "Closed_Fist": "Victory", "Victory": "Open_Palm"}
    if thrown_sign == bot_result:
        message = "Tie!"
    elif beats[thrown_sign] == bot_result:
        message = "You win!"
    else:
        message = "You lose!"
    cv.putText(frame, message, (margin_size+titleW//2, 70), cv.FONT_HERSHEY_SIMPLEX, 2, white, 4)
    
def robotRPS():
    match random.randint(1, 1):
        case 1:
            return random.choice(list(hand_sign.keys()))
       

MODEL_PATH = Path(__file__).with_name("gesture_recognizer.task")

options = mp.tasks.vision.GestureRecognizerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
    canned_gesture_classifier_options=RPS_signs,
)

cap = cv.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")
for monitor in get_monitors():
    print(f"Monitor: {monitor.name} | Resolution: {monitor.width}x{monitor.height}")
    if monitor.is_primary:
        primary_width, primary_height = monitor.width, monitor.height
cap.set(cv.CAP_PROP_FRAME_WIDTH, primary_width)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, primary_height)
start = time.monotonic()
last_timestamp_ms = -1
countdown_start = None   # set while counting down
frozen = None            # set while the picture is frozen

with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
    while True:
        if frozen is None:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = max(int((time.monotonic() - start) * 1000), last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            result = recognizer.recognize_for_video(mp_image, timestamp_ms)

            h, w = frame.shape[:2]
            margin_size = 150
            name = result.gestures[0][0].category_name if result.gestures else ""

           

            cv.rectangle(frame, (0, 0), (w, 100), trojan_darkblue, -1)
            cv.rectangle(frame, (w - margin_size, 0), (w, h), trojan_darkblue, -1)
            #text under this or gonee
            
            (titleW, titleH), baseline =cv.getTextSize("Cyber RPS", cv.FONT_HERSHEY_SIMPLEX, .8, 2)
            cv.putText(frame, "Cyber RPS", (margin_size//2, margin_size//2-titleH//2),
                cv.FONT_HERSHEY_SIMPLEX, 0.8, white, 2)
            
            
            cv.putText(frame, hand_sign.get(name, "..."), (w - margin_size + 10, 40),
                       cv.FONT_HERSHEY_SIMPLEX, 0.8, white, 2)
            for hand in result.hand_landmarks:
                for point in hand:
                    cv.circle(frame, (int(point.x * w), int(point.y * h)), 4, trojan_blue, -1)

            # thumb up to start game process
            if name == "Thumb_Up" and countdown_start is None:
                cv.putText(frame, hand_sign.get(name, "..."), (w - margin_size + 10, 40),
                    cv.FONT_HERSHEY_SIMPLEX, 0.8, white, 2)
                countdown_start = time.monotonic()

            if countdown_start is not None:
                elapsed = time.monotonic() - countdown_start
                if elapsed >= 3:
                    countdown_start = None
                    playRPS(name)
                    cv.imshow("Hand tracking ('q' to quit, 'r' to reset)", frame)
                    cv.waitKey(3000)

                else:
                    # 50% opacity grey box in the middle
                    cx, cy = w // 2, h // 2
                    cv.putText(frame, str(3 - int(elapsed)), (cx - 35, cy + 35),
                               cv.FONT_HERSHEY_SIMPLEX, 3.5, white, 6)

        cv.imshow("Hand tracking ('q' to quit, 'r' to reset)", frame if frozen is None else frozen)
        key = cv.waitKey(1 if frozen is None else 30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            frozen = None

cap.release()
cv.destroyAllWindows()