from ultralytics import YOLO
import cv2
import time

# Chosen classes to detect
classes_to_detect = [0, 73, 67]  # 0person, 39bottle, 67cell phone, 73book

# Load model
model = YOLO('./models/yolo11s.pt')

# Open webcam
cap = cv2.VideoCapture(0)

print("Press 'q' to quit")
fps_list = []

while True:
    start = time.time()
    
    # Read frame
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run detection
    results = model(frame, classes=classes_to_detect, verbose=False)
    
    # Calculate FPS
    inference_time = time.time() - start
    fps = 1 / inference_time
    fps_list.append(fps)
    
    # Draw results
    annotated = results[0].plot()
    
    # Add FPS text
    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Display
    cv2.imshow('YOLO Detection', annotated)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Print statistics
# print(f"\n Laptop Performance:")
# print(f"Average FPS: {sum(fps_list)/len(fps_list):.1f}")
# print(f"Average Inference Time: {1000/sum(fps_list)*len(fps_list):.1f}ms")