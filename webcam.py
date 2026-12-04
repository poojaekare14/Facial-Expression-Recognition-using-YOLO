
from ultralytics import YOLO
import cv2

# Load trained YOLO11 model
model = YOLO("best.pt")

# Open laptop camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Unable to open laptop camera")
    exit()

print("Camera started. Press Q to stop.")

while True:

    # Read camera frame
    ret, frame = cap.read()

    if not ret:
        print("Unable to read camera frame")
        break

    # Predict multiple facial expressions
    results = model.predict(
        frame,
        conf=0.10,
        imgsz=960,
        iou=0.7,
        verbose=False
    )

    # Draw bounding boxes, labels and confidence scores
    output = results[0].plot()

    # Count detected faces
    total_faces = len(results[0].boxes)

    # Display face count
    cv2.putText(
        output,
        f"Faces Detected: {total_faces}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Display output
    cv2.imshow("YOLO11 Facial Expression Recognition", output)

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release camera
cap.release()
cv2.destroyAllWindows()
