import cv2
from ultralytics import YOLO

# Load YOLO nano model
model = YOLO("yolov8n.pt")

# Show available classes
print("Available classes:")
for i, cls in model.names.items():
    print(f"{i}: {cls}")

# Input target class from user
target_class = input("Enter target class name (e.g., person, bottle): ").strip().lower()

# Real widths for common objects (in meters)
REAL_WIDTHS = {
    "person": 0.4,
    "bottle": 0.07,
    "cell phone": 0.075,
    "book": 0.15,
    "chair": 0.5,
    "cup": 0.08,
    "laptop": 0.3,
    "keyboard": 0.45,
    "mouse": 0.07,
    "backpack": 0.35,
    "handbag": 0.3,
    "banana": 0.2,
    "apple": 0.08,
    "orange": 0.08,
    "car": 1.8,
    "motorbike": 0.7
}
REAL_WIDTH = REAL_WIDTHS.get(target_class, 0.3)  # default width if unknown

# Constants
FOCAL_LENGTH = 1000               # Calibrate this for your webcam
STOP_DISTANCE = 0.2               # Minimum safe distance to stop
MAX_DISTANCE = 5.0                # Ignore objects farther than this
MAX_PIXEL_WIDTH = 500             # Treat very wide boxes as close
AREA_RATIO_THRESHOLD = 0.25       # If object occupies >25% of frame, it's close

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_h, frame_w = frame.shape[:2]
    frame_area = frame_h * frame_w
    center_x = frame_w // 2
    detected = False

    results = model(frame)[0]

    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id].lower()

        if cls_name == target_class:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            pixel_width = x2 - x1
            box_area = (x2 - x1) * (y2 - y1)

            # Distance estimation logic
            distance = None

            if 0 < pixel_width < MAX_PIXEL_WIDTH:
                distance = (REAL_WIDTH * FOCAL_LENGTH) / pixel_width
            elif box_area / frame_area > AREA_RATIO_THRESHOLD:
                distance = STOP_DISTANCE
            else:
                distance = None

            # Clamp distance
            if distance is not None:
                distance = round(min(distance, MAX_DISTANCE), 2)

            # Determine direction
            if distance is not None and distance <= STOP_DISTANCE:
                action = "Stop"
            elif cx < center_x - 80:
                action = "Turn Left"
            elif cx > center_x + 80:
                action = "Turn Right"
            else:
                action = "Move Forward"

            detected = True

            # Draw bounding box and info
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, (y1 + y2) // 2), 5, (0, 0, 255), -1)

            label = f"{cls_name} | Dist: {distance:.2f}m" if distance else f"{cls_name} | Distance: N/A"
            cv2.putText(frame, label, (x1, y1 - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(frame, f"Action: {action}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            print(f"[{cls_name}] Distance: {distance} m | Action: {action}")
            break  # only process the first matching object

    if not detected:
        cv2.putText(frame, f"'{target_class}' not detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Draw vertical center line
    cv2.line(frame, (center_x, 0), (center_x, frame_h), (255, 0, 0), 1)

    cv2.imshow("Object Tracking & Distance", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
