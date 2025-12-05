"""
Jetson Nano YOLO Deployment Script - Phase 1
Benchmarks PyTorch and TensorRT models for edge deployment (OR-04, OR-07)

Usage:
    python3 jetson_deploy.py --step all           # Run full pipeline
    python3 jetson_deploy.py --step pytorch       # Benchmark PyTorch only
    python3 jetson_deploy.py --step export        # Export to TensorRT only
    python3 jetson_deploy.py --step tensorrt      # Benchmark TensorRT only
    python3 jetson_deploy.py --step compare       # Generate comparison report
"""

import time
import pandas as pd
from ultralytics import YOLO
import os
import argparse
from pathlib import Path


class JetsonBenchmark:
    """Handles model benchmarking and deployment for test purposes on Jetson Nano"""
    
    def __init__(self, models_dir='models', test_image='testimages/test_image3.jpg', 
                 classes=[0, 73, 67], num_runs=10):
        """
        Initialize benchmark configuration
        
        Args:
            models_dir: Directory containing model files
            test_image: Path to test image
            classes: List of COCO class IDs to detect (0=person, 73=book, 67=cell phone)
            num_runs: Number of inference runs for averaging
        """
        self.models_dir = Path(models_dir)
        self.test_image = test_image
        self.classes = classes
        self.num_runs = num_runs
        
        self.models_to_test = [
            'yolov10s.pt', 'yolov10m.pt', 'yolov10l.pt',
            'yolo11s.pt', 'yolo11m.pt', 'yolo11l.pt'
        ]
        
        # Verify test image exists
        if not Path(self.test_image).exists():
            raise FileNotFoundError(f"Test image not found: {self.test_image}")
    
    def _benchmark_model(self, model_path, model_type='PyTorch'):
        """
        Benchmark a single model
        
        Args:
            model_path: Path to model file
            model_type: Type of model ('PyTorch' or 'TensorRT')
            
        Returns:
            dict: Benchmark results
        """
        model = YOLO(model_path)
        
        # Warm-up run
        _ = model(self.test_image, classes=self.classes, verbose=False)
        
        # Timed inference runs
        inference_times = []
        for _ in range(self.num_runs):
            start_time = time.time()
            result = model(self.test_image, classes=self.classes, verbose=False)
            inference_time = (time.time() - start_time) * 1000  # Convert to ms
            inference_times.append(inference_time)
        
        # Calculate metrics
        avg_time = sum(inference_times) / len(inference_times)
        fps = 1000 / avg_time
        num_detections = len(result[0].boxes) if result[0].boxes else 0
        
        return {
            'Model': model_path.stem,
            'Version': model_type,
            'Device': 'Jetson Nano',
            'Inference Time (ms)': round(avg_time, 2),
            'FPS': round(fps, 1),
            'Detections': num_detections
        }
    
    def benchmark_pytorch(self):
        """Benchmark PyTorch models (Version 1)"""
        print("\n" + "=" * 60)
        print("VERSION 1: PyTorch Models on Jetson Nano")
        print("=" * 60)
        print(f"Test image: {self.test_image}")
        print(f"Classes: {self.classes}")
        print(f"Runs per model: {self.num_runs}")
        print("=" * 60)
        
        results = []
        
        for model_name in self.models_to_test:
            model_path = self.models_dir / model_name
            
            if not model_path.exists():
                print(f"\n[SKIP] {model_name} not found")
                continue
            
            print(f"\n[TEST] {model_name}")
            
            try:
                result = self._benchmark_model(model_path, 'PyTorch')
                results.append(result)
                print(f"  Inference: {result['Inference Time (ms)']}ms | FPS: {result['FPS']}")
            except Exception as e:
                print(f"  [ERROR] {e}")
        
        # Save results
        df = pd.DataFrame(results)
        output_file = 'jetson_pytorch_results.csv'
        df.to_csv(output_file, index=False)
        
        print(f"\n[SAVED] {output_file}")
        print("\n" + "=" * 60)
        print(df.to_string(index=False))
        print("=" * 60)
        
        return df
    
    def export_to_tensorrt(self):
        """Export PyTorch models to TensorRT (Version 2 preparation)"""
        print("\n" + "=" * 60)
        print("EXPORTING TO TENSORRT")
        print("=" * 60)
        print("Note: This may take 5-10 minutes per model")
        print("=" * 60)
        
        for model_name in self.models_to_test:
            model_path = self.models_dir / model_name
            engine_path = model_path.with_suffix('.engine')
            
            # Skip if already exists
            if engine_path.exists():
                print(f"\n[EXISTS] {engine_path.name}")
                continue
            
            if not model_path.exists():
                print(f"\n[SKIP] {model_name} not found")
                continue
            
            print(f"\n[EXPORT] {model_name} -> {engine_path.name}")
            
            try:
                model = YOLO(model_path)
                model.export(format='engine', half=True)  # FP16 precision
                print(f"  [SUCCESS] TensorRT engine created")
            except Exception as e:
                print(f"  [ERROR] {e}")
        
        print("\n[COMPLETE] TensorRT export finished")
    
    def benchmark_tensorrt(self):
        """Benchmark TensorRT models (Version 2)"""
        print("\n" + "=" * 60)
        print("VERSION 2: TensorRT Models on Jetson Nano")
        print("=" * 60)
        print(f"Test image: {self.test_image}")
        print(f"Classes: {self.classes}")
        print(f"Runs per model: {self.num_runs}")
        print("=" * 60)
        
        results = []
        
        for model_name in self.models_to_test:
            engine_name = model_name.replace('.pt', '.engine')
            engine_path = self.models_dir / engine_name
            
            if not engine_path.exists():
                print(f"\n[SKIP] {engine_name} not found")
                continue
            
            print(f"\n[TEST] {engine_name}")
            
            try:
                result = self._benchmark_model(engine_path, 'TensorRT')
                results.append(result)
                print(f"  Inference: {result['Inference Time (ms)']}ms | FPS: {result['FPS']}")
            except Exception as e:
                print(f"  [ERROR] {e}")
        
        # Save results
        df = pd.DataFrame(results)
        output_file = 'jetson_tensorrt_results.csv'
        df.to_csv(output_file, index=False)
        
        print(f"\n[SAVED] {output_file}")
        print("\n" + "=" * 60)
        print(df.to_string(index=False))
        print("=" * 60)
        
        return df
    
    def compare_results(self):
        """Generate comprehensive comparison report"""
        print("\n" + "=" * 60)
        print("PERFORMANCE COMPARISON")
        print("=" * 60)
        
        try:
            # Load all results
            laptop_df = pd.read_csv('laptop_baseline_results.csv')
            jetson_pytorch_df = pd.read_csv('jetson_pytorch_results.csv')
            jetson_trt_df = pd.read_csv('jetson_tensorrt_results.csv')
            
            # Combine all results
            combined = pd.concat([laptop_df, jetson_pytorch_df, jetson_trt_df], 
                                ignore_index=True)
            
            print("\n" + combined.to_string(index=False))
            
            # Calculate TensorRT speedup
            print("\n" + "=" * 60)
            print("TENSORRT SPEEDUP ANALYSIS (OR-07)")
            print("=" * 60)
            
            model_bases = ['yolov10s', 'yolov10m', 'yolov10l', 
                          'yolo11s', 'yolo11m', 'yolo11l']
            
            for model_base in model_bases:
                pytorch_rows = jetson_pytorch_df[jetson_pytorch_df['Model'] == model_base]
                trt_rows = jetson_trt_df[jetson_trt_df['Model'] == model_base]
                
                if not pytorch_rows.empty and not trt_rows.empty:
                    pytorch_time = pytorch_rows['Inference Time (ms)'].values[0]
                    trt_time = trt_rows['Inference Time (ms)'].values[0]
                    speedup = pytorch_time / trt_time
                    
                    print(f"{model_base:12s}: {speedup:.2f}x speedup "
                          f"({pytorch_time:.1f}ms -> {trt_time:.1f}ms)")
            
            # Save combined results
            combined.to_csv('complete_comparison.csv', index=False)
            print(f"\n[SAVED] complete_comparison.csv")
            
        except FileNotFoundError as e:
            print(f"\n[ERROR] Missing results file: {e}")
            print("Run benchmarks first (--step pytorch, then --step tensorrt)")
        except Exception as e:
            print(f"\n[ERROR] {e}")


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(
        description='Jetson Nano YOLO Deployment - Phase 1',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 jetson_deploy.py --step all           # Run full pipeline
  python3 jetson_deploy.py --step pytorch       # Benchmark PyTorch only
  python3 jetson_deploy.py --step tensorrt      # Benchmark TensorRT only
        """
    )
    
    parser.add_argument(
        '--step',
        type=str,
        default='all',
        choices=['all', 'pytorch', 'export', 'tensorrt', 'compare'],
        help='Which step to run'
    )
    
    parser.add_argument(
        '--models-dir',
        type=str,
        default='models',
        help='Directory containing model files (default: models)'
    )
    
    parser.add_argument(
        '--test-image',
        type=str,
        default='testimages/test_image3.jpg',
        help='Path to test image (default: testimages/test_image3.jpg)'
    )
    
    args = parser.parse_args()
    
    # Initialize benchmark
    print("=" * 60)
    print("JETSON NANO YOLO DEPLOYMENT - PHASE 1")
    print("=" * 60)
    
    try:
        benchmark = JetsonBenchmark(
            models_dir=args.models_dir,
            test_image=args.test_image
        )
        
        # Execute requested step
        if args.step == 'all':
            print("\n[START] Running full pipeline...")
            benchmark.benchmark_pytorch()
            benchmark.export_to_tensorrt()
            benchmark.benchmark_tensorrt()
            benchmark.compare_results()
            print("\n[COMPLETE] Phase 1 deployment finished")
            
        elif args.step == 'pytorch':
            benchmark.benchmark_pytorch()
            
        elif args.step == 'export':
            benchmark.export_to_tensorrt()
            
        elif args.step == 'tensorrt':
            benchmark.benchmark_tensorrt()
            
        elif args.step == 'compare':
            benchmark.compare_results()
            
    except Exception as e:
        print(f"\n[FATAL ERROR] {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())