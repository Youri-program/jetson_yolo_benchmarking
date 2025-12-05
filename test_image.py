from ultralytics import YOLO
import cv2

# Chosen classes to detect
classes_to_detect = [0, 73, 67]  # 0person, 39bottle, 67cell phone, 73book

# Load model YOLOv11s
model = YOLO('./models/yolo11s.pt')

# Test with an image
image_path = './testimages/test_image3.jpg'

# Run detection
results = model(image_path, classes=classes_to_detect)

# Display results
annotated = results[0].plot()  # Draw bounding boxes
cv2.imshow('Detection', annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Print what was detected
print("\nDetected objects:")
for box in results[0].boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])
    class_name = model.names[class_id]
    print(f"  - {class_name}: {confidence:.2%} confidence")