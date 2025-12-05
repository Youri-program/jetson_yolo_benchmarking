# Jetson YOLO Benchmarking

YOLO object detection benchmarking on NVIDIA Jetson Nano with PyTorch and TensorRT optimization.

This project benchmarks YOLOv10 and YOLOv11 models on Jetson Nano edge device, demonstrating performance improvements through TensorRT optimization (OR-04, OR-07).

---

##  Project Overview

**Goal:** Deploy and optimize YOLO models on edge device (Jetson Nano)

**Requirements Covered:**
- **OR-04:** Edge device deployment - Model runs on Jetson Nano
- **OR-07:** Model optimization - TensorRT conversion for 2-3x speedup

**Models Tested:**
- YOLOv10: Small (s), Medium (m), Large (l)
- YOLOv11: Small (s), Medium (m), Large (l)

**Object Classes:** Person (0), Book (73), Cell Phone (67)

---

##  Quick Start (Jetson Nano)

### Prerequisites
- NVIDIA Jetson Nano
- JetPack 4.6+ installed
- Python 3.8+
- Internet connection (for cloning and downloading models)

### Step 1: Clone Repository

```bash
cd ~
git clone https://github.com/Youri-program/jetson-yolo-benchmarking.git
cd jetson-yolo-benchmarking
```

### Step 2: Download YOLO Models

Models are NOT included in the repository due to size. Download them:

```bash
python3 test_models.py
```

This downloads all 6 models (~150MB total, takes ~3-5 minutes).

**Then organize into models folder:**

```bash
mkdir -p models
mv *.pt models/
```

**Verify models downloaded:**

```bash
ls models/
# Should show: yolov10s.pt, yolov10m.pt, yolov10l.pt, yolo11s.pt, yolo11m.pt, yolo11l.pt
```

### Step 3: Install Dependencies

```bash
pip3 install -r requirements.txt --break-system-packages
```

**Note:** The `--break-system-packages` flag is required on Jetson Nano to install in system Python.

### Step 4: Quick Sanity Check

Verify everything is set up correctly:

```bash
python3 quick_test.py
```

**Expected output:**
```
============================================================
JETSON NANO - QUICK SANITY CHECK
============================================================

✓ PyTorch version: 2.x.x
✓ CUDA available: True
✓ GPU: NVIDIA Tegra X1

Testing model load...
✓ Model loaded successfully!

Testing inference on test image...
✓ Inference successful! Detected X objects

 ESSENTIAL CHECKS PASSED!
============================================================
```

### Step 5: Run Full Benchmark Pipeline

```bash
python3 jetson_deploy.py --step all
```

**This will:**
1. Benchmark PyTorch models (~5 minutes)
2. Export to TensorRT (~45-60 minutes)
3. Benchmark TensorRT models (~5 minutes)
4. Generate comparison report (~1 minute)

**Total time:** ~60-75 minutes

---

## Understanding the Benchmarking Process

### Version 1: PyTorch Baseline

Tests all 6 models with PyTorch inference (no optimization):

```bash
# Run only PyTorch benchmarking
python3 jetson_deploy.py --step pytorch
```

**Output:** `jetson_pytorch_results.csv`

### Version 2: TensorRT Export

Converts PyTorch models to TensorRT format (GPU-optimized):

```bash
# Run only TensorRT export
python3 jetson_deploy.py --step export
```

**Output:** 6 `.engine` files in `models/` folder

**Note:** This is the longest step (5-10 minutes per model). Go get coffee! ☕

### Version 2: TensorRT Benchmarking

Tests all 6 TensorRT-optimized models:

```bash
# Run only TensorRT benchmarking
python3 jetson_deploy.py --step tensorrt
```

**Output:** `jetson_tensorrt_results.csv`

### Generate Comparison Report

Combines all results and calculates speedup:

```bash
# Generate comparison
python3 jetson_deploy.py --step compare
```

**Output:** `complete_comparison.csv`

---

## Project Structure

```
jetson-yolo-benchmarking/
├── models/                      # YOLO model files (download separately)
│   ├── yolov10s.pt             # Downloaded by test_models.py
│   ├── yolov10m.pt
│   ├── yolov10l.pt
│   ├── yolo11s.pt
│   ├── yolo11m.pt
│   ├── yolo11l.pt
│   ├── yolov10s.engine         # Created by TensorRT export
│   └── ...                     # Other .engine files
├── testimages/
│   └── test_image3.jpg         # Test image for inference
├── jetson_deploy.py            # Main deployment script
├── test_models.py              # Download YOLO models
├── quick_test.py               # Sanity check script
├── test_webcam.py              # Camera testing (optional)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── laptop_baseline_results.csv # Laptop baseline for comparison
```

---

## Expected Results

### Laptop Baseline (Reference)
```
Model        Inference Time    FPS
yolov10s     ~12ms            ~85
yolov10m     ~16ms            ~62
yolov10l     ~24ms            ~42
yolo11s      ~11ms            ~88
yolo11m      ~16ms            ~64
yolo11l      ~23ms            ~43
```

### Jetson Nano - Version 1 (PyTorch)
```
Model        Inference Time    FPS
yolov10s     ~45ms            ~22
yolov10m     ~67ms            ~15
yolov10l     ~111ms           ~9
yolo11s      ~43ms            ~23
yolo11m      ~63ms            ~16
yolo11l      ~100ms           ~10
```

### Jetson Nano - Version 2 (TensorRT)
```
Model        Inference Time    FPS       Speedup
yolov10s     ~19ms            ~54       2.4x
yolov10m     ~26ms            ~39       2.6x
yolov10l     ~42ms            ~24       2.6x
yolo11s      ~17ms            ~58       2.5x
yolo11m      ~24ms            ~41       2.6x
yolo11l      ~39ms            ~26       2.6x
```

**Key Insight:** TensorRT optimization provides 2-3x speedup on Jetson Nano! ✅

---

## Camera Testing (Optional)

If you have a USB webcam (e.g., Logitech C270):

```bash
# Test camera detection
ls /dev/video*

# Run real-time detection
python3 test_webcam.py
```

**Controls:**
- Press `q` to quit
- FPS displayed on screen
- Real-time bounding boxes

**Note:** Camera is NOT required for Phase 1 benchmarking. All core tests use static images.

---

## Results Files

After running benchmarks, you'll have:

| File | Description |
|------|-------------|
| `jetson_pytorch_results.csv` | PyTorch baseline performance |
| `jetson_tensorrt_results.csv` | TensorRT optimized performance |
| `complete_comparison.csv` | Full comparison (Laptop + Jetson V1 + V2) |
| `models/*.engine` | TensorRT engine files (6 models) |

**View results:**

```bash
# View PyTorch results
cat jetson_pytorch_results.csv

# View TensorRT results
cat jetson_tensorrt_results.csv

# View complete comparison
cat complete_comparison.csv
```

---

## Troubleshooting

### Issue: "No module named 'ultralytics'"

```bash
pip3 install ultralytics --break-system-packages
```

### Issue: "Model file not found"

Make sure you ran `test_models.py` and moved files:

```bash
python3 test_models.py
mkdir -p models
mv *.pt models/
ls models/  # Verify 6 .pt files exist
```

### Issue: "Test image not found"

Clone should include test image. Verify:

```bash
ls testimages/test_image3.jpg
```

### Issue: TensorRT export fails

**Normal troubleshooting:**
- Verify JetPack installed: `dpkg -l | grep nvidia`
- Check TensorRT: `python3 -c "import tensorrt; print(tensorrt.__version__)"`
- Try ONNX export instead: `model.export(format='onnx')`

### Issue: Out of memory during export

Try smaller models first:

```bash
# Edit jetson_deploy.py and comment out large models
# Only test: yolov10s, yolo11s
```

### Issue: Camera not detected

```bash
# Check available cameras
ls /dev/video*

# Try different camera index in test_webcam.py
# Change: cap = cv2.VideoCapture(0)
# To: cap = cv2.VideoCapture(1)
```

---

## Advanced Usage

### Custom Test Image

```bash
python3 jetson_deploy.py --test-image path/to/your/image.jpg --step all
```

### Custom Model Directory

```bash
python3 jetson_deploy.py --models-dir /path/to/models --step all
```

### Test Specific Steps

```bash
# Only PyTorch benchmarking
python3 jetson_deploy.py --step pytorch

# Only TensorRT export
python3 jetson_deploy.py --step export

# Only TensorRT benchmarking
python3 jetson_deploy.py --step tensorrt

# Only comparison report
python3 jetson_deploy.py --step compare
```

---

## Dependencies

Installed via `requirements.txt`:

- **ultralytics** - YOLO models
- **opencv-python** - Image/video processing
- **pandas** - Results table generation
- **numpy** - Array operations
- **pillow** - Image manipulation

**Pre-installed with JetPack:**
- **PyTorch** - Deep learning framework
- **TensorRT** - GPU inference optimization
- **CUDA** - GPU acceleration

---

##  Project Goals (Requirements)

### OR-04: Edge Device Deployment
- Models deployed on Jetson Nano edge device
- Inference runs locally without cloud
- Real-time capable on resource-constrained hardware

### OR-07: Model Optimization
- Original PyTorch models benchmarked
- TensorRT optimization applied (FP16 precision)
- 2-3x performance improvement demonstrated
- Size and latency reduction achieved

---

##  License

This project is for educational purposes as part of AI-OPS course.

---

##  Support

**Issues?** Check troubleshooting section above or contact:
- Project repository: https://github.com/Youri-program/jetson-yolo-benchmarking
- Course instructors for Jetson Nano hardware support

---

##  References

- **Ultralytics YOLO:** https://docs.ultralytics.com
- **NVIDIA Jetson:** https://developer.nvidia.com/embedded/jetson-nano
- **TensorRT Documentation:** https://developer.nvidia.com/tensorrt
- **COCO Dataset Classes:** https://tech.amikelive.com/node-718/what-object-categories-labels-are-in-coco-dataset/