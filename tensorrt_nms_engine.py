#!/usr/bin/env python3
"""
TensorRT NMS Engine Builder and Inference Script
Parses YOLO detections, applies NMS, and calculates performance metrics
"""

import tensorrt as trt
import numpy as np
import time
from typing import List, Tuple, Dict
import argparse
from pathlib import Path


class LatencyMetrics:
    """Calculate and store latency metrics"""
    
    def __init__(self):
        self.latencies = []
    
    def add(self, latency_ms: float):
        """Add a latency measurement"""
        self.latencies.append(latency_ms)
    
    def calculate_metrics(self) -> Dict[str, float]:
        """Calculate throughput and percentile metrics"""
        if not self.latencies:
            return {}
        
        sorted_latencies = sorted(self.latencies)
        n = len(sorted_latencies)
        
        metrics = {
            'mean_latency_ms': np.mean(sorted_latencies),
            'median_latency_ms': np.median(sorted_latencies),
            'min_latency_ms': min(sorted_latencies),
            'max_latency_ms': max(sorted_latencies),
            'p50_ms': np.percentile(sorted_latencies, 50),
            'p95_ms': np.percentile(sorted_latencies, 95),
            'p99_ms': np.percentile(sorted_latencies, 99),
            'throughput_fps': 1000.0 / np.mean(sorted_latencies),
            'num_samples': n
        }
        
        return metrics
    
    def print_metrics(self):
        """Print formatted metrics"""
        metrics = self.calculate_metrics()
        if not metrics:
            print("No metrics to display")
            return
        
        print("\n" + "="*60)
        print("PERFORMANCE METRICS")
        print("="*60)
        print(f"Total Samples:        {metrics['num_samples']}")
        print(f"Mean Latency:         {metrics['mean_latency_ms']:.3f} ms")
        print(f"Median Latency:       {metrics['median_latency_ms']:.3f} ms")
        print(f"Min Latency:          {metrics['min_latency_ms']:.3f} ms")
        print(f"Max Latency:          {metrics['max_latency_ms']:.3f} ms")
        print(f"P50 (50th percentile): {metrics['p50_ms']:.3f} ms")
        print(f"P95 (95th percentile): {metrics['p95_ms']:.3f} ms")
        print(f"P99 (99th percentile): {metrics['p99_ms']:.3f} ms")
        print(f"Throughput:           {metrics['throughput_fps']:.2f} FPS")
        print("="*60 + "\n")


class YOLODetectionParser:
    """Parse YOLO detection results from text file"""
    
    @staticmethod
    def parse_detections_file(filepath: str, coordinate_format: str = 'auto') -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Parse YOLO detections from text file
        
        Supported formats:
        1. YOLOv11: image_name class_id confidence x_center y_center width height x1 y1 x2 y2
        2. Standard: batch_idx class_id score x1 y1 x2 y2
        3. Simple: class_id score x1 y1 x2 y2 (assumes batch_idx=0)
        
        Args:
            filepath: Path to detections file
            coordinate_format: 'auto', 'corners', 'center' - auto-detects from file
        
        Returns:
            boxes: numpy array of shape [batch_size, num_boxes, 4] in corner format [x1, y1, x2, y2]
            scores: numpy array of shape [batch_size, num_boxes, num_classes]
            metadata: dict with image_names mapping if present
        """
        detections = []
        image_to_batch = {}  # Map image names to batch indices
        batch_counter = 0
        
        with open(filepath, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith('#') or line.startswith('='):
                    continue
                
                parts = line.split()
                
                try:
                    # YOLOv11 format: image_name class_id confidence x_center y_center width height x1 y1 x2 y2
                    if len(parts) == 11:
                        image_name = parts[0]
                        class_id = int(parts[1])
                        score = float(parts[2])
                        x_center, y_center = float(parts[3]), float(parts[4])
                        width, height = float(parts[5]), float(parts[6])
                        x1, y1 = float(parts[7]), float(parts[8])
                        x2, y2 = float(parts[9]), float(parts[10])
                        
                        # Assign batch index based on image name
                        if image_name not in image_to_batch:
                            image_to_batch[image_name] = batch_counter
                            batch_counter += 1
                        batch_idx = image_to_batch[image_name]
                        
                        # Use corner coordinates (x1, y1, x2, y2)
                        box = [x1, y1, x2, y2]
                    
                    # Standard format: batch_idx class_id score x1 y1 x2 y2
                    elif len(parts) == 7:
                        batch_idx = int(float(parts[0]))
                        class_id = int(float(parts[1]))
                        score = float(parts[2])
                        x1, y1 = float(parts[3]), float(parts[4])
                        x2, y2 = float(parts[5]), float(parts[6])
                        box = [x1, y1, x2, y2]
                    
                    # Simple format: class_id score x1 y1 x2 y2 (batch_idx=0)
                    elif len(parts) == 6:
                        batch_idx = 0
                        class_id = int(float(parts[0]))
                        score = float(parts[1])
                        x1, y1 = float(parts[2]), float(parts[3])
                        x2, y2 = float(parts[4]), float(parts[5])
                        box = [x1, y1, x2, y2]
                    
                    else:
                        print(f"Warning: Line {line_num}: Unsupported format ({len(parts)} fields): {line}")
                        continue
                    
                    detections.append({
                        'batch_idx': batch_idx,
                        'class_id': class_id,
                        'score': score,
                        'box': box
                    })
                
                except (ValueError, IndexError) as e:
                    print(f"Warning: Line {line_num}: Failed to parse: {line} - {e}")
                    continue
        
        if not detections:
            raise ValueError("No valid detections found in file")
        
        # Organize detections by batch
        batch_indices = set(d['batch_idx'] for d in detections)
        num_batches = max(batch_indices) + 1
        
        # Get unique classes present
        unique_classes = sorted(set(d['class_id'] for d in detections))
        max_class_id = max(unique_classes)
        num_unique_classes = len(unique_classes)
        
        # Determine number of classes for tensor allocation
        # Use max_class_id + 1 to maintain original class IDs (sparse representation)
        num_classes = max_class_id + 1
        
        # Group detections by batch
        batch_detections = {i: [] for i in range(num_batches)}
        for det in detections:
            batch_detections[det['batch_idx']].append(det)
        
        # Find max boxes per batch
        max_boxes = max(len(dets) for dets in batch_detections.values())
        
        # Create arrays (sparse - preserves original class IDs)
        boxes = np.zeros((num_batches, max_boxes, 4), dtype=np.float32)
        scores = np.zeros((num_batches, max_boxes, num_classes), dtype=np.float32)
        
        for batch_idx, dets in batch_detections.items():
            for box_idx, det in enumerate(dets):
                boxes[batch_idx, box_idx] = det['box']
                scores[batch_idx, box_idx, det['class_id']] = det['score']
        
        # Create metadata
        metadata = {
            'num_detections': len(detections),
            'num_batches': num_batches,
            'num_classes': num_classes,
            'num_unique_classes': num_unique_classes,
            'unique_class_ids': unique_classes,
            'max_class_id': max_class_id,
            'max_boxes_per_batch': max_boxes,
            'image_to_batch': image_to_batch if image_to_batch else None,
            'is_sparse': num_unique_classes < num_classes
        }
        
        return boxes, scores, metadata


class TensorRTNMSEngine:
    """Build and run TensorRT NMS engine"""
    
    def __init__(self, 
                 max_output_boxes_per_class: int = 100,
                 iou_threshold: float = 0.45,
                 score_threshold: float = 0.25,
                 bounding_box_format: str = 'CORNER_PAIRS',
                 topk_box_limit: int = 5000):
        """
        Initialize NMS engine builder
        
        Args:
            max_output_boxes_per_class: Maximum boxes per class after NMS
            iou_threshold: IoU threshold for NMS
            score_threshold: Score threshold for filtering boxes
            bounding_box_format: 'CORNER_PAIRS' or 'CENTER_SIZES'
            topk_box_limit: Maximum filtered boxes considered
        """
        self.max_output_boxes_per_class = max_output_boxes_per_class
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.bounding_box_format = bounding_box_format
        self.topk_box_limit = topk_box_limit
        
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.engine = None
        self.context = None
        self._use_dynamic_max_boxes = False  # Flag for runtime max_boxes input
    
    def build_engine(self, boxes_shape: Tuple, scores_shape: Tuple) -> trt.ICudaEngine:
        """
        Build TensorRT NMS engine
        
        Args:
            boxes_shape: Shape of boxes tensor (batch, num_boxes, 4) or (batch, num_boxes, num_classes, 4)
            scores_shape: Shape of scores tensor (batch, num_boxes, num_classes)
        """
        print(f"Building engine with:")
        print(f"  Boxes shape: {boxes_shape}")
        print(f"  Scores shape: {scores_shape}")
        print(f"  Max boxes per class: {self.max_output_boxes_per_class}")
        print(f"  IoU threshold: {self.iou_threshold}")
        print(f"  Score threshold: {self.score_threshold}")
        
        builder = trt.Builder(self.logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        config = builder.create_builder_config()
        
        # Set memory pool limit (2GB)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        
        # Create input tensors
        boxes_input = network.add_input(
            name="boxes",
            dtype=trt.float32,
            shape=boxes_shape
        )
        
        scores_input = network.add_input(
            name="scores",
            dtype=trt.float32,
            shape=scores_shape
        )
        
        print(f"  Input tensors created successfully")
        
        # Apply score threshold filtering BEFORE NMS
        # Create a threshold constant
        score_threshold_const = network.add_constant(
            shape=(1, 1, 1),
            weights=trt.Weights(np.array([[[self.score_threshold]]], dtype=np.float32))
        ).get_output(0)
        
        # Create comparison: scores >= score_threshold
        threshold_mask = network.add_elementwise(
            scores_input,
            score_threshold_const,
            trt.ElementWiseOperation.GREATER
        ).get_output(0)
        
        # Apply mask to scores (set below-threshold scores to 0)
        scores_masked = network.add_elementwise(
            scores_input,
            network.add_cast(threshold_mask, trt.float32).get_output(0),
            trt.ElementWiseOperation.PROD
        ).get_output(0)
        
        print(f"  Score threshold filtering added: {self.score_threshold}")
        
        # Create constant for max_output_boxes_per_class (required parameter)
        max_output_boxes = network.add_constant(
            shape=(1,),
            weights=trt.Weights(np.array([self.max_output_boxes_per_class], dtype=np.int32))
        ).get_output(0)
        
        # Squeeze/reshape to 0D
        squeeze_layer = network.add_shuffle(max_output_boxes)
        squeeze_layer.reshape_dims = ()  # 0D tensor
        max_output_boxes_scalar = squeeze_layer.get_output(0)
        
        print(f"  Max output boxes constant created: {self.max_output_boxes_per_class}")
        
        # Create IoU threshold as 0D scalar
        iou_threshold_1d = network.add_constant(
            shape=(1,),
            weights=trt.Weights(np.array([self.iou_threshold], dtype=np.float32))
        ).get_output(0)
        
        iou_threshold_squeeze = network.add_shuffle(iou_threshold_1d)
        iou_threshold_squeeze.reshape_dims = ()
        iou_threshold_scalar = iou_threshold_squeeze.get_output(0)
        
        print(f"  IoU threshold constant created: {self.iou_threshold}")
        
        # CRITICAL FIX: Use dynamic input for max_output_boxes_per_class
        # The TensorRT NMS layer has issues with constant scalars, so we make it a network input
        print(f"  Creating NMS layer with dynamic max_boxes input...")
        
        max_boxes_input = network.add_input(
            name="max_output_boxes_per_class",
            dtype=trt.int32,
            shape=()  # Scalar input
        )
        
        nms_layer = network.add_nms(
            boxes=boxes_input,
            scores=scores_masked,  # Use pre-filtered scores
            max_output_boxes_per_class=max_boxes_input
        )
        
        if nms_layer is None:
            raise RuntimeError("Failed to create NMS layer - returned None")
        
        print(f"  NMS layer created successfully (using dynamic input)")
        self._use_dynamic_max_boxes = True  # Flag to remember we need to provide this at runtime
        
        # Try to set IoU threshold as optional input
        try:
            nms_layer.set_input(3, iou_threshold_scalar)
            print(f"  IoU threshold set successfully")
        except Exception as e:
            print(f"  Note: Could not set IoU threshold as input (using default): {e}")
        
        print(f"  Optional settings configured")
        
        # Configure NMS layer
        if self.bounding_box_format == 'CORNER_PAIRS':
            nms_layer.bounding_box_format = trt.BoundingBoxFormat.CORNER_PAIRS
        else:
            nms_layer.bounding_box_format = trt.BoundingBoxFormat.CENTER_SIZES
        
        nms_layer.topk_box_limit = self.topk_box_limit
        nms_layer.indices_type = trt.DataType.INT32
        
        print(f"  NMS layer configured:")
        print(f"    - Bounding box format: {self.bounding_box_format}")
        print(f"    - TopK limit: {self.topk_box_limit}")
        print(f"    - Indices type: INT32")
        
        # Mark outputs
        selected_indices = nms_layer.get_output(0)
        num_output_boxes = nms_layer.get_output(1)
        
        selected_indices.name = "selected_indices"
        num_output_boxes.name = "num_output_boxes"
        
        network.mark_output(selected_indices)
        network.mark_output(num_output_boxes)
        
        print(f"  Outputs marked successfully")
        
        # Build engine
        print("  Serializing network... This may take a while...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            raise RuntimeError("Failed to build TensorRT engine")
        
        runtime = trt.Runtime(self.logger)
        self.engine = runtime.deserialize_cuda_engine(serialized_engine)
        self.context = self.engine.create_execution_context()
        
        print("Engine built successfully!")
        return self.engine
    
    def infer(self, boxes: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Run NMS inference
        
        Args:
            boxes: Input boxes array
            scores: Input scores array
            
        Returns:
            selected_indices: Array of (batch_idx, class_idx, box_idx) tuples
            num_output_boxes: Number of selected boxes
        """
        if self.context is None:
            raise RuntimeError("Engine not built. Call build_engine() first")
        
        import pycuda.driver as cuda
        import pycuda.autoinit
        
        # Allocate device memory
        d_boxes = cuda.mem_alloc(boxes.nbytes)
        d_scores = cuda.mem_alloc(scores.nbytes)
        
        # Calculate max output size
        batch_size = boxes.shape[0]
        num_classes = scores.shape[2]
        num_boxes = boxes.shape[1]
        max_outputs = batch_size * num_classes * min(num_boxes, self.max_output_boxes_per_class)
        
        h_selected_indices = np.zeros((max_outputs, 3), dtype=np.int32)
        h_num_output_boxes = np.zeros((1,), dtype=np.int32)
        
        d_selected_indices = cuda.mem_alloc(h_selected_indices.nbytes)
        d_num_output_boxes = cuda.mem_alloc(h_num_output_boxes.nbytes)
        
        # Copy inputs to device
        cuda.memcpy_htod(d_boxes, boxes)
        cuda.memcpy_htod(d_scores, scores)
        
        # Set input shapes
        self.context.set_input_shape("boxes", boxes.shape)
        self.context.set_input_shape("scores", scores.shape)
        
        # Handle dynamic max_boxes input if used
        if hasattr(self, '_use_dynamic_max_boxes') and self._use_dynamic_max_boxes:
            # Allocate and set max_output_boxes_per_class value
            h_max_boxes = np.array(self.max_output_boxes_per_class, dtype=np.int32)
            d_max_boxes = cuda.mem_alloc(h_max_boxes.nbytes)
            cuda.memcpy_htod(d_max_boxes, h_max_boxes)
            
            self.context.set_input_shape("max_output_boxes_per_class", ())
            
            # Create bindings with max_boxes as input
            bindings = [
                int(d_boxes),
                int(d_scores),
                int(d_max_boxes),  # Dynamic max_boxes input
                int(d_selected_indices),
                int(d_num_output_boxes)
            ]
        else:
            # Create bindings without max_boxes (using constant)
            bindings = [
                int(d_boxes),
                int(d_scores),
                int(d_selected_indices),
                int(d_num_output_boxes)
            ]
        
        # Execute
        start_time = time.perf_counter()
        self.context.execute_v2(bindings)
        end_time = time.perf_counter()
        
        latency_ms = (end_time - start_time) * 1000.0
        
        # Copy outputs back
        cuda.memcpy_dtoh(h_selected_indices, d_selected_indices)
        cuda.memcpy_dtoh(h_num_output_boxes, d_num_output_boxes)
        
        num_outputs = h_num_output_boxes[0]
        
        return h_selected_indices[:num_outputs], num_outputs, latency_ms
    
    def save_engine(self, filepath: str):
        """Save serialized engine to file"""
        if self.engine is None:
            raise RuntimeError("No engine to save")
        
        with open(filepath, 'wb') as f:
            f.write(self.engine.serialize())
        print(f"Engine saved to {filepath}")
    
    def load_engine(self, filepath: str):
        """Load serialized engine from file"""
        runtime = trt.Runtime(self.logger)
        
        with open(filepath, 'rb') as f:
            serialized_engine = f.read()
        
        self.engine = runtime.deserialize_cuda_engine(serialized_engine)
        self.context = self.engine.create_execution_context()
        print(f"Engine loaded from {filepath}")


def write_nms_results(filepath: str, selected_indices: np.ndarray, 
                      boxes: np.ndarray, scores: np.ndarray, num_outputs: int,
                      metadata: Dict = None):
    """
    Write NMS results to text file
    
    Format: batch_idx class_idx box_idx score x1 y1 x2 y2 [image_name]
    """
    # Create reverse mapping from batch_idx to image_name
    batch_to_image = {}
    if metadata and metadata.get('image_to_batch'):
        batch_to_image = {v: k for k, v in metadata['image_to_batch'].items()}
    
    with open(filepath, 'w') as f:
        f.write("# NMS Results\n")
        if batch_to_image:
            f.write("# Format: image_name class_idx box_idx score x1 y1 x2 y2\n")
        else:
            f.write("# Format: batch_idx class_idx box_idx score x1 y1 x2 y2\n")
        f.write("#" + "="*76 + "\n\n")
        
        for i in range(num_outputs):
            batch_idx, class_idx, box_idx = selected_indices[i]
            score = scores[batch_idx, box_idx, class_idx]
            x1, y1, x2, y2 = boxes[batch_idx, box_idx]
            
            if batch_idx in batch_to_image:
                # Write with image name
                image_name = batch_to_image[batch_idx]
                f.write(f"{image_name} {class_idx} {box_idx} {score:.6f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}\n")
            else:
                # Write with batch index
                f.write(f"{batch_idx} {class_idx} {box_idx} {score:.6f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}\n")
    
    print(f"Results written to {filepath}")
    if metadata:
        print(f"  - {num_outputs} detections after NMS")
        print(f"  - {metadata.get('num_batches', 0)} images/batches")
        print(f"  - {metadata.get('num_unique_classes', 0)} unique classes present")
        if metadata.get('is_sparse'):
            print(f"  - Class IDs: {metadata.get('unique_class_ids', [])[: 10]}{'...' if len(metadata.get('unique_class_ids', [])) > 10 else ''}")


def main():
    parser = argparse.ArgumentParser(description='TensorRT NMS Engine Builder and Inference')
    parser.add_argument('--input', type=str, required=True, help='Input detections file')
    parser.add_argument('--output', type=str, default='nms_results.txt', help='Output results file')
    parser.add_argument('--engine', type=str, default='nms_engine.trt', help='Engine file path')
    parser.add_argument('--num-runs', type=int, default=100, help='Number of inference runs for metrics')
    parser.add_argument('--max-boxes-per-class', type=int, default=100, help='Max output boxes per class')
    parser.add_argument('--iou-threshold', type=float, default=0.45, help='IoU threshold')
    parser.add_argument('--score-threshold', type=float, default=0.25, help='Score threshold')
    parser.add_argument('--topk-limit', type=int, default=5000, help='TopK box limit')
    parser.add_argument('--build-only', action='store_true', help='Only build engine, do not run inference')
    parser.add_argument('--load-engine', action='store_true', help='Load existing engine instead of building')
    
    args = parser.parse_args()
    
    # Parse input detections
    print(f"Parsing detections from {args.input}...")
    parser_obj = YOLODetectionParser()
    boxes, scores, metadata = parser_obj.parse_detections_file(args.input)
    
    print(f"\n{'='*60}")
    print("DETECTION PARSING SUMMARY")
    print('='*60)
    print(f"Input file:           {args.input}")
    print(f"Total detections:     {metadata['num_detections']}")
    print(f"Images/Batches:       {metadata['num_batches']}")
    print(f"Unique classes:       {metadata['num_unique_classes']}")
    print(f"Class IDs present:    {metadata['unique_class_ids'][:10]}{'...' if len(metadata['unique_class_ids']) > 10 else ''}")
    print(f"Max class ID:         {metadata['max_class_id']}")
    print(f"Tensor num_classes:   {metadata['num_classes']} {'(SPARSE!)' if metadata['is_sparse'] else '(DENSE)'}")
    if metadata['is_sparse']:
        sparsity = (1 - metadata['num_unique_classes'] / metadata['num_classes']) * 100
        print(f"Class sparsity:       {sparsity:.1f}% ({metadata['num_classes'] - metadata['num_unique_classes']} empty class slots)")
    print(f"Max boxes per batch:  {metadata['max_boxes_per_batch']}")
    print(f"Boxes shape:          {boxes.shape}")
    print(f"Scores shape:         {scores.shape}")
    if metadata.get('image_to_batch'):
        print(f"Image names:          {len(metadata['image_to_batch'])} unique images")
        print(f"Sample images:        {list(metadata['image_to_batch'].keys())[:3]}")
    print('='*60 + '\n')
    
    # Create NMS engine
    nms_engine = TensorRTNMSEngine(
        max_output_boxes_per_class=args.max_boxes_per_class,
        iou_threshold=args.iou_threshold,
        score_threshold=args.score_threshold,
        topk_box_limit=args.topk_limit
    )
    
    # Build or load engine
    if args.load_engine:
        print(f"Loading engine from {args.engine}...")
        nms_engine.load_engine(args.engine)
    else:
        print("Building TensorRT engine...")
        nms_engine.build_engine(boxes.shape, scores.shape)
        nms_engine.save_engine(args.engine)
    
    if args.build_only:
        print("Build complete. Exiting.")
        return
    
    # Run inference and collect metrics
    print(f"\nRunning {args.num_runs} inference iterations...")
    metrics = LatencyMetrics()
    
    selected_indices = None
    num_outputs = 0
    
    for i in range(args.num_runs):
        selected_indices, num_outputs, latency_ms = nms_engine.infer(boxes, scores)
        metrics.add(latency_ms)
        
        if (i + 1) % 10 == 0:
            print(f"  Completed {i + 1}/{args.num_runs} runs...")
    
    # Write results from last run
    print(f"\nWriting NMS results...")
    write_nms_results(args.output, selected_indices, boxes, scores, num_outputs, metadata)
    
    print(f"\nNMS FILTERING SUMMARY:")
    print(f"  Input detections:     {metadata['num_detections']}")
    print(f"  Output detections:    {num_outputs}")
    print(f"  Reduction:            {((1 - num_outputs/metadata['num_detections']) * 100):.1f}%")
    print(f"  Unique classes used:  {metadata['num_unique_classes']}")
    print(f"  Images processed:     {metadata['num_batches']}")
    print()
    
    # Print metrics
    metrics.print_metrics()
    
    # Save metrics to file
    metrics_dict = metrics.calculate_metrics()
    metrics_file = args.output.replace('.txt', '_metrics.txt')
    with open(metrics_file, 'w') as f:
        f.write("Performance Metrics\n")
        f.write("=" * 60 + "\n")
        for key, value in metrics_dict.items():
            f.write(f"{key}: {value}\n")
    
    print(f"Metrics saved to {metrics_file}")


if __name__ == "__main__":
    main()