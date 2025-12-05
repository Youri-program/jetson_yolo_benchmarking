from ultralytics import YOLO

# Models to export
models = [
    'models/yolov10s.pt', 'models/yolov10m.pt', 'models/yolov10l.pt',
    'models/yolo11s.pt', 'models/yolo11m.pt', 'models/yolo11l.pt'
]

print("Exporting models to ONNX format...")
for model_name in models:
    print(f"\nExporting {model_name}...")
    model = YOLO(model_name)
    model.export(format='onnx')  # Creates .onnx file
    print(f"✓ {model_name} → {model_name.replace('.pt', '.onnx')}")

print("\n All models exported to ONNX")