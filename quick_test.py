"""
Quick sanity check - run this first on Jetson to verify everything works
"""

from ultralytics import YOLO
import cv2
import torch

print("="*60)
print(" JETSON NANO - QUICK SANITY CHECK")
print("="*60)

# Check PyTorch
print(f"\n PyTorch version: {torch.__version__}")
print(f" CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f" GPU: {torch.cuda.get_device_name(0)}")

# Check Ultralytics
print(f" Ultralytics YOLO installed")

# Test loading a model
print(f"\nTesting model load...")
try:
    model = YOLO('models/yolov11s.pt')
    print(" Model loaded successfully!")
except Exception as e:
    print(f" Error loading model: {e}")

# Test inference
print(f"\nTesting inference on test image...")
try:
    results = model('testimages/test_image3.jpg', classes=[0, 73, 67])
    detections = len(results[0].boxes)
    print(f" Inference successful! Detected {detections} objects")
except Exception as e:
    print(f" Error during inference: {e}")

# Test camera
print(f"\nTesting camera access...")
try:
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    if ret:
        print(f" Camera working! Frame size: {frame.shape}")
    else:
        print(f"  Camera found but couldn't read frame")
except Exception as e:
    print(f" Error accessing camera: {e}")

print("\n" + "="*60)
print(" SANITY CHECK COMPLETE!")
print("="*60)
print("\nIf all checks passed, you're ready to run:")
print("  python jetson_deploy.py --step all")
print("="*60)