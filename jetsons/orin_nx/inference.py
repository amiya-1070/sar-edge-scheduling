import time
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
from cuda.bindings import driver


class TensorRTDetector:

    def __init__(
        self,
        engine_path,
        confidence_threshold=0.25,
        nms_threshold=0.45
    ):
        self.engine_path = Path(engine_path)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold

        self.logger = trt.Logger(trt.Logger.WARNING)

        self._check(driver.cuInit(0), "CUDA initialization")

        self.device = driver.cuDeviceGet(0)[1]
        self.cuda_context = driver.cuDevicePrimaryCtxRetain(
            self.device
        )[1]

        self._check(
            driver.cuCtxSetCurrent(self.cuda_context),
            "Setting CUDA context"
        )

        self.runtime = trt.Runtime(self.logger)

        with open(self.engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(
                f.read()
            )

        if self.engine is None:
            raise RuntimeError(
                f"Could not load engine: {self.engine_path}"
            )

        self.context = self.engine.create_execution_context()

        if self.context is None:
            raise RuntimeError("Could not create TensorRT context")

        self.input_name = None
        self.output_name = None

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)

            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_name = name

        if not self.input_name or not self.output_name:
            raise RuntimeError("Unexpected engine tensor configuration")

        input_shape = tuple(
            self.engine.get_tensor_shape(self.input_name)
        )
        output_shape = tuple(
            self.engine.get_tensor_shape(self.output_name)
        )

        if len(input_shape) != 4 or input_shape[0] != 1:
            raise RuntimeError(f"Unsupported input shape: {input_shape}")

        if len(output_shape) != 3 or output_shape[0] != 1:
            raise RuntimeError(f"Unsupported output shape: {output_shape}")

        if output_shape[1] != 5:
            raise RuntimeError(
                f"Expected single-class YOLO output, got {output_shape}"
            )

        self.input_height = input_shape[2]
        self.input_width = input_shape[3]

        self.input_size = int(np.prod(input_shape)) * 4
        self.output_size = int(np.prod(output_shape)) * 4

        self.input_host = np.empty(input_shape, dtype=np.float32)
        self.output_host = np.empty(output_shape, dtype=np.float32)

        self.input_device = self._check(
            driver.cuMemAlloc(self.input_size),
            "Input GPU allocation"
        )[1]

        self.output_device = self._check(
            driver.cuMemAlloc(self.output_size),
            "Output GPU allocation"
        )[1]

        self.stream = self._check(
            driver.cuStreamCreate(0),
            "CUDA stream creation"
        )[1]

        if not self.context.set_tensor_address(
            self.input_name, int(self.input_device)
        ):
            raise RuntimeError("Could not bind input tensor")

        if not self.context.set_tensor_address(
            self.output_name, int(self.output_device)
        ):
            raise RuntimeError("Could not bind output tensor")

        print(f"Loaded engine: {self.engine_path.name}")
        print(f"Input: {input_shape}")
        print(f"Output: {output_shape}")

    @staticmethod
    def _check(result, operation):
        if result[0] != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(
                f"{operation} failed: {result[0]}"
            )
        return result

    def preprocess(self, image):
        original_height, original_width = image.shape[:2]

        ratio = min(
            self.input_width / original_width,
            self.input_height / original_height
        )

        new_width = int(round(original_width * ratio))
        new_height = int(round(original_height * ratio))

        resized = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_LINEAR
        )

        pad_width = self.input_width - new_width
        pad_height = self.input_height - new_height

        left = int(round(pad_width / 2 - 0.1))
        right = int(round(pad_width / 2 + 0.1))
        top = int(round(pad_height / 2 - 0.1))
        bottom = int(round(pad_height / 2 + 0.1))

        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114)
        )

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.ascontiguousarray(tensor)

        self.input_host[0] = tensor

        return ratio, left, top, original_width, original_height

    def decode(self, ratio, pad_left, pad_top, original_width, original_height):
        predictions = self.output_host[0].T

        boxes = predictions[:, :4]
        scores = predictions[:, 4]

        valid = scores > self.confidence_threshold

        boxes = boxes[valid]
        scores = scores[valid]

        if len(boxes) == 0:
            return []

        # YOLO center-format boxes -> corner-format boxes.
        x_center = boxes[:, 0]
        y_center = boxes[:, 1]
        width = boxes[:, 2]
        height = boxes[:, 3]

        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2

        # Remove letterbox padding and reverse resizing.
        x1 = (x1 - pad_left) / ratio
        y1 = (y1 - pad_top) / ratio
        x2 = (x2 - pad_left) / ratio
        y2 = (y2 - pad_top) / ratio

        x1 = np.clip(x1, 0, original_width)
        y1 = np.clip(y1, 0, original_height)
        x2 = np.clip(x2, 0, original_width)
        y2 = np.clip(y2, 0, original_height)

        # OpenCV NMSBoxes expects x, y, width, height.
        nms_boxes = [
            [
                float(x1[i]),
                float(y1[i]),
                float(x2[i] - x1[i]),
                float(y2[i] - y1[i])
            ]
            for i in range(len(scores))
        ]

        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            scores.astype(float).tolist(),
            self.confidence_threshold,
            self.nms_threshold
        )

        if len(indices) == 0:
            return []

        indices = np.asarray(indices).reshape(-1)

        detections = []

        for i in indices:
            detections.append({
                "bbox": [
                    round(float(x1[i]), 2),
                    round(float(y1[i]), 2),
                    round(float(x2[i]), 2),
                    round(float(y2[i]), 2)
                ],
                "confidence": round(float(scores[i]), 4),
                "class_id": 0,
                "class_name": "ship"
            })

        return detections

    def infer_array(self, image):
        if image is None or image.size == 0:
            raise ValueError("Invalid input image")

        driver.cuCtxSetCurrent(self.cuda_context)

        ratio, left, top, original_width, original_height = (
            self.preprocess(image)
        )

        start = time.perf_counter()

        self._check(
            driver.cuMemcpyHtoD(
                self.input_device,
                self.input_host,
                self.input_size
            ),
            "Input transfer"
        )

        success = self.context.execute_async_v3(
            int(self.stream)
        )

        if not success:
            raise RuntimeError("TensorRT inference failed")

        self._check(
            driver.cuMemcpyDtoH(
                self.output_host,
                self.output_device,
                self.output_size
            ),
            "Output transfer"
        )

        self._check(
            driver.cuStreamSynchronize(self.stream),
            "CUDA synchronization"
        )

        inference_time = (
            time.perf_counter() - start
        ) * 1000.0

        detections = self.decode(
            ratio,
            left,
            top,
            original_width,
            original_height
        )

        return {
            "detections": detections,
            "inference_time_ms": round(inference_time, 3),
            "image_width": original_width,
            "image_height": original_height
        }

    def infer(self, image_path):
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(
                f"Could not read image: {image_path}"
            )

        return self.infer_array(image)

    def close(self):
        if getattr(self, "cuda_context", None) is None:
            return

        driver.cuCtxSetCurrent(self.cuda_context)

        if getattr(self, "stream", None) is not None:
            driver.cuStreamSynchronize(self.stream)
            driver.cuStreamDestroy(self.stream)
            self.stream = None

        if getattr(self, "input_device", None) is not None:
            driver.cuMemFree(self.input_device)
            self.input_device = None

        if getattr(self, "output_device", None) is not None:
            driver.cuMemFree(self.output_device)
            self.output_device = None

        driver.cuDevicePrimaryCtxRelease(self.device)
        self.cuda_context = None


if __name__ == "__main__":

    base_dir = Path.home() / "sar-edge-scheduling"

    engine_path = (
        base_dir / "engines" / "yolov8n_320_fp16.engine"
    )

    image_path = (
        base_dir / "test_images" / "P0004_0_800_8189_8989.png"
    )

    detector = TensorRTDetector(engine_path)

    try:
        result = detector.infer(image_path)

        print("\n========== INFERENCE RESULTS ==========")
        print(f"Image: {image_path.name}")
        print(f"Dimensions: {result['image_width']} x {result['image_height']}")
        print(f"Inference time: {result['inference_time_ms']} ms")
        print(f"Ships detected: {len(result['detections'])}")

        for i, detection in enumerate(result["detections"], 1):
            print(f"\nDetection {i}:")
            print(f"  Bounding box: {detection['bbox']}")
            print(f"  Confidence: {detection['confidence']}")

    finally:
        detector.close()
