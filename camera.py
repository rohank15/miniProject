import cv2
import numpy as np
from detection import AccidentDetectionModel

# =============================
# Load model
# =============================
model = AccidentDetectionModel("model.json", "model_weights.h5")

# =============================
# Config
# =============================
VIDEO_PATH = "test1.mp4"
ACCIDENT_THRESHOLD = 0.6
DISPLAY_WIDTH = 1280     
DISPLAY_HEIGHT = 720     
font = cv2.FONT_HERSHEY_SIMPLEX

# =============================
# Main application
# =============================
def startapplication():
    video = cv2.VideoCapture(VIDEO_PATH)

    if not video.isOpened():
        print("Could not open video file")
        return

    fps = video.get(cv2.CAP_PROP_FPS)
    delay = int(1000 / fps) if fps > 0 else 30

    while True:
        ret, frame = video.read()
        if not ret:
            print("Video finished")
            break

        # =============================
        # Preprocess for model (original frame)
        # =============================
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        roi = cv2.resize(rgb, (250, 250))
        roi = roi[np.newaxis, :, :]

        # =============================
        # Predict accident probability
        # =============================
        accident_prob = 1-model.predict_accident_prob(roi)
        accident_pct = round(accident_prob * 100, 2)

        if accident_prob > ACCIDENT_THRESHOLD:
            label = "ACCIDENT"
            color = (0, 0, 255)
        else:
            label = "NO ACCIDENT"
            color = (0, 255, 0)

        # =============================
        # Resize frame for display
        # =============================
        display_frame = cv2.resize(
            frame,
            (DISPLAY_WIDTH, DISPLAY_HEIGHT),
            interpolation=cv2.INTER_LINEAR
        )

        # =============================
        # Draw UI on display frame
        # =============================
        cv2.rectangle(display_frame, (0, 0), (DISPLAY_WIDTH, 80), (0, 0, 0), -1)
        cv2.putText(
            display_frame,
            f"{label} | Accident Probability: {accident_pct:.2f}%",
            (20, 55),
            font,
            1.1,
            color,
            2
        )

        cv2.imshow("Accident Detection System", display_frame)

        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

    video.release()
    cv2.destroyAllWindows()


# =============================
# Run
# =============================
if __name__ == "__main__":
    startapplication()
