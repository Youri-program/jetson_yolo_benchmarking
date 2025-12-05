import time
import pandas as pd
from ultralytics import YOLO
import cv2

# Models to test
models_to_test = [
    'models/yolov10s.pt', 'models/yolov10m.pt', 'models/yolov10l.pt',
    'models/yolo11s.pt', 'models/yolo11m.pt', 'models/yolo11l.pt'
]

# Chosen classes to detect
classes_to_detect = [0, 73, 67]  # 0person, 39bottle, 67cell phone, 73book

# Test image
test_image = './testimages/test_image3.jpg'

results = []

print("BENCHMARK: PyTorch Models (Laptop Baseline)")
print("=" * 60)

for model_name in models_to_test:
    print(f"\nTesting {model_name}...")
    
    # Load model
    model = YOLO(model_name)
    
    # Warm-up run
    _ = model(test_image, classes=classes_to_detect, verbose=False)
    
    # Timed inference (10 runs)
    times = []
    for i in range(10):
        start = time.time()
        result = model(test_image, classes=classes_to_detect, verbose=False)
        inference_time = (time.time() - start) * 1000  # ms
        times.append(inference_time)
    
    avg_time = sum(times) / len(times)
    fps = 1000 / avg_time
    
    results.append({
        'Model': model_name.replace('.pt', ''),
        'Device': 'Laptop (PyTorch)',
        'Inference Time (ms)': round(avg_time, 2),
        'FPS': round(fps, 1),
        'Detections': len(result[0].boxes) if result[0].boxes else 0
    })
    
    print(f"   Avg Inference: {avg_time:.2f}ms | FPS: {fps:.1f}")

# Create DataFrame
df = pd.DataFrame(results)

print("\n\n LAPTOP BASELINE PERFORMANCE")
print("=" * 60)
print(df.to_string(index=False))

# Save results
df.to_csv('laptop_baseline_results.csv', index=False)
print("\n Results saved to 'laptop_baseline_results.csv'")