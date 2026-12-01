import ctypes
import ctypes.util
import time
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt


BASE_DIR = Path.home() / "sar-edge-scheduling"
ENGINE_DIR = BASE_DIR / "engines"
TEST_IMAGE = BASE_DIR / "test_images" / "P0004_0_800_8189_8989.png"

MODEL = "n"
RESOLUTION = 320

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45


class CUDADriver:
    def __init__(self):
        cuda_path = ctypes.util.find_library("cuda")

        if cuda_path is None:
            raise RuntimeError("Could not find libcuda.so")

        self.cuda = ctypes.CDLL(cuda_path)
        self._configure_functions()

        self._check(self.cuda.cuInit(0), "cuInit")

        self.device = ctypes.c_int()

        self._check(
            self.cuda.cuDeviceGet(
                ctypes.byref(self.device),
                0
            ),
            "cuDeviceGet"
        )

        self.context = ctypes.c_void_p()

        self._check(
            self.cuda.cuDevicePrimaryCtxRetain(
                ctypes.byref(self.context),
                self.device
            ),
            "cuDevicePrimaryCtxRetain"
        )

        self.activate()

        self.stream = ctypes.c_void_p()

        self._check(
            self.cuda.cuStreamCreate(
                ctypes.byref(self.stream),
                0
            ),
            "cuStreamCreate"
        )

    def _configure_functions(self):
        self.cuda.cuInit.argtypes = [ctypes.c_uint]
        self.cuda.cuInit.restype = ctypes.c_int

        self.cuda.cuDeviceGet.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int
        ]
        self.cuda.cuDeviceGet.restype = ctypes.c_int

        self.cuda.cuDevicePrimaryCtxRetain.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int
        ]
        self.cuda.cuDevicePrimaryCtxRetain.restype = ctypes.c_int

        self.cuda.cuCtxSetCurrent.argtypes = [
            ctypes.c_void_p
        ]
        self.cuda.cuCtxSetCurrent.restype = ctypes.c_int

        self.cuda.cuStreamCreate.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint
        ]
        self.cuda.cuStreamCreate.restype = ctypes.c_int

        self.cuda.cuStreamSynchronize.argtypes = [
            ctypes.c_void_p
        ]
        self.cuda.cuStreamSynchronize.restype = ctypes.c_int

        self.cuda.cuStreamDestroy_v2.argtypes = [
            ctypes.c_void_p
        ]
        self.cuda.cuStreamDestroy_v2.restype = ctypes.c_int

        self.cuda.cuMemAlloc_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t
        ]
        self.cuda.cuMemAlloc_v2.restype = ctypes.c_int

        self.cuda.cuMemFree_v2.argtypes = [
            ctypes.c_uint64
        ]
        self.cuda.cuMemFree_v2.restype = ctypes.c_int

        self.cuda.cuMemcpyHtoD_v2.argtypes = [
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_size_t
        ]
        self.cuda.cuMemcpyHtoD_v2.restype = ctypes.c_int

        self.cuda.cuMemcpyDtoH_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_size_t
        ]
        self.cuda.cuMemcpyDtoH_v2.restype = ctypes.c_int

        if hasattr(self.cuda, "cuDevicePrimaryCtxRelease_v2"):
            self.cuda.cuDevicePrimaryCtxRelease_v2.argtypes = [
                ctypes.c_int
            ]
            self.cuda.cuDevicePrimaryCtxRelease_v2.restype = ctypes.c_int

    @staticmethod
    def _check(result, operation):
        if result != 0:
            raise RuntimeError(
                f"CUDA error in {operation}: {result}"
            )

    def activate(self):
        self._check(
            self.cuda.cuCtxSetCurrent(self.context),
            "cuCtxSetCurrent"
        )

    def allocate(self, size):
        self.activate()

        pointer = ctypes.c_uint64()

        self._check(
            self.cuda.cuMemAlloc_v2(
                ctypes.byref(pointer),
                size
            ),
            "cuMemAlloc"
        )

        return pointer.value

    def copy_to_device(self, device_pointer, host_array):
        self.activate()

        host_array = np.ascontiguousarray(host_array)

        self._check(
            self.cuda.cuMemcpyHtoD_v2(
                device_pointer,
                ctypes.c_void_p(host_array.ctypes.data),
                host_array.nbytes
            ),
            "cuMemcpyHtoD"
        )

    def copy_to_host(self, host_array, device_pointer):
        self.activate()

        host_array = np.ascontiguousarray(host_array)

        self._check(
            self.cuda.cuMemcpyDtoH_v2(
                ctypes.c_void_p(host_array.ctypes.data),
                device_pointer,
                host_array.nbytes
            ),
            "cuMemcpyDtoH"
        )

        return host_array

    def synchronize(self):
        self.activate()

        self._check(
            self.cuda.cuStreamSynchronize(self.stream),
            "cuStreamSynchronize"
        )

    def close(self):
        self.activate()

        if self.stream:
            self.cuda.cuStreamSynchronize(self.stream)
            self.cuda.cuStreamDestroy_v2(self.stream)
            self.stream = ctypes.c_void_p()

        if hasattr(self.cuda, "cuDevicePrimaryCtxRelease_v2"):
            self.cuda.cuDevicePrimaryCtxRelease_v2(self.device)


class TensorRTDetector:
    def __init__(self, engine_path):
        self.engine_path = Path(engine_path)

        if not self.engine_path.exists():
            raise FileNotFoundError(
                f"Engine not found: {self.engine_path}"
            )

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        self.cuda = CUDADriver()

        with open(self.engine_path, "rb") as file:
            engine_data = file.read()

        self.engine = self.runtime.deserialize_cuda_engine(
            engine_data
        )

        if self.engine is None:
            raise RuntimeError("TensorRT engine deserialization failed")

        self.context = self.engine.create_execution_context()

        if self.context is None:
            raise RuntimeError("Could not create execution context")

        self._initialize_bindings()

        print(f"Loaded engine: {self.engine_path.name}")
        print(f"Input shape: {self.input_shape}")
        print(f"Output shape: {self.output_shape}")

    def _initialize_bindings(self):
        if self.engine.num_bindings != 2:
            raise RuntimeError(
                f"Expected 2 bindings, got {self.engine.num_bindings}"
            )

        self.input_index = None
        self.output_index = None

        for index in range(self.engine.num_bindings):
            shape = tuple(
                self.engine.get_binding_shape(index)
            )

            if self.engine.binding_is_input(index):
                self.input_index = index
                self.input_shape = shape
            else:
                self.output_index = index
                self.output_shape = shape

        if self.input_index is None or self.output_index is None:
            raise RuntimeError("Could not identify input/output bindings")

        if any(d < 0 for d in self.input_shape + self.output_shape):
            raise RuntimeError("Dynamic engine shapes are not supported")

        self.host_input = np.empty(
            self.input_shape,
            dtype=np.float32
        )

        self.host_output = np.empty(
            self.output_shape,
            dtype=np.float32
        )

        self.device_input = self.cuda.allocate(
            self.host_input.nbytes
        )

        self.device_output = self.cuda.allocate(
            self.host_output.nbytes
        )

        self.bindings = [0] * self.engine.num_bindings

        self.bindings[self.input_index] = self.device_input
        self.bindings[self.output_index] = self.device_output

    def preprocess(self, image):
        original_height, original_width = image.shape[:2]

        input_height = self.input_shape[2]
        input_width = self.input_shape[3]

        scale = min(
            input_width / original_width,
            input_height / original_height
        )

        resized_width = int(round(original_width * scale))
        resized_height = int(round(original_height * scale))

        resized = cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR
        )

        pad_width = input_width - resized_width
        pad_height = input_height - resized_height

        left = pad_width // 2
        right = pad_width - left
        top = pad_height // 2
        bottom = pad_height - top

        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114)
        )

        rgb = cv2.cvtColor(
            padded,
            cv2.COLOR_BGR2RGB
        )

        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)

        return (
            np.ascontiguousarray(tensor),
            scale,
            left,
            top,
            original_width,
            original_height
        )

    @staticmethod
    def calculate_iou(box, boxes):
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        intersection = (
            np.maximum(0, x2 - x1) *
            np.maximum(0, y2 - y1)
        )

        area1 = (
            (box[2] - box[0]) *
            (box[3] - box[1])
        )

        area2 = (
            (boxes[:, 2] - boxes[:, 0]) *
            (boxes[:, 3] - boxes[:, 1])
        )

        union = area1 + area2 - intersection

        return intersection / np.maximum(union, 1e-7)

    def nms(self, boxes, scores):
        if len(boxes) == 0:
            return []

        order = np.argsort(scores)[::-1]
        keep = []

        while len(order) > 0:
            current = order[0]
            keep.append(current)

            if len(order) == 1:
                break

            remaining = order[1:]

            ious = self.calculate_iou(
                boxes[current],
                boxes[remaining]
            )

            order = remaining[ious <= IOU_THRESHOLD]

        return keep

    def postprocess(
        self,
        output,
        scale,
        pad_left,
        pad_top,
        original_width,
        original_height
    ):
        predictions = np.squeeze(output)

        if predictions.ndim != 2:
            raise RuntimeError(
                f"Unexpected output shape: {predictions.shape}"
            )

        if predictions.shape[0] == 5:
            predictions = predictions.T
        elif predictions.shape[1] != 5:
            raise RuntimeError(
                f"Expected 5 output channels, got {predictions.shape}"
            )

        boxes = predictions[:, :4]
        scores = predictions[:, 4]

        valid = scores >= CONF_THRESHOLD

        boxes = boxes[valid]
        scores = scores[valid]

        if len(boxes) == 0:
            return []

        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2

        boxes = np.stack(
            [x1, y1, x2, y2],
            axis=1
        )

        boxes[:, [0, 2]] -= pad_left
        boxes[:, [1, 3]] -= pad_top

        boxes /= scale

        boxes[:, [0, 2]] = np.clip(
            boxes[:, [0, 2]],
            0,
            original_width
        )

        boxes[:, [1, 3]] = np.clip(
            boxes[:, [1, 3]],
            0,
            original_height
        )

        keep = self.nms(boxes, scores)

        detections = []

        for index in keep:
            box = boxes[index]

            detections.append({
                "bbox": [
                    round(float(box[0]), 2),
                    round(float(box[1]), 2),
                    round(float(box[2]), 2),
                    round(float(box[3]), 2)
                ],
                "confidence": round(float(scores[index]), 4),
                "class_id": 0
            })

        return detections

    def infer_array(self, image):
        if image is None or image.size == 0:
            raise ValueError("Input image is empty")

        self.cuda.activate()
        timings = {}
        start = time.perf_counter()

        (
            input_tensor,
            scale,
            pad_left,
            pad_top,
            original_width,
            original_height
        ) = self.preprocess(image)

        np.copyto(self.host_input, input_tensor)
        timings["preprocess_ms"] = (time.perf_counter() - start)*1000.0
        start = time.perf_counter()

        self.cuda.copy_to_device(
            self.device_input,
            self.host_input
        )
        self.cuda.synchronize()
        timings["h2d_ms"] = (time.perf_counter()-start)*1000.0
        start = time.perf_counter()

        success = self.context.execute_async_v2(
            bindings=self.bindings,
            stream_handle=self.cuda.stream.value
        )

        if not success:
            raise RuntimeError("TensorRT execution failed")
        self.cuda.synchronize()
        timings["tensorrt_ms"] = (time.perf_counter() - start)*1000.0

        start = time.perf_counter()

        self.cuda.copy_to_host(
            self.host_output,
            self.device_output
        )

        self.cuda.synchronize()
        timings["d2h_ms"] = (time.perf_counter() - start)*1000.0
        start - time.perf_counter()

        detections = self.postprocess(
            self.host_output,
            scale,
            pad_left,
            pad_top,
            original_width,
            original_height
        )

        timings["post_process_m"] = (time.perf_counter() - start)*1000.0
        measured_inference_ms = (timings["h2d_ms"] + timings["tensorrt_ms"] + timings["d2h_ms"])

        print("[TIMING]" + " | ".join(f"{key}={value:.3f}ms" for key,value in timings.items()) + f" | measured_inference={measured_inference_ms:.3f}ms",flush=True)

        return {
            "detections": detections,
            "inference_time_ms": round(measured_inference_ms, 3),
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
        if not hasattr(self, "cuda") or self.cuda is None:
            return

        self.cuda.activate()

        if getattr(self, "device_input", None):
            self.cuda.cuda.cuMemFree_v2(self.device_input)
            self.device_input = None

        if getattr(self, "device_output", None):
            self.cuda.cuda.cuMemFree_v2(self.device_output)
            self.device_output = None

        self.cuda.close()
        self.cuda = None


def main():
    engine_path = (
        ENGINE_DIR /
        f"yolov8{MODEL}_{RESOLUTION}_fp16.engine"
    )

    detector = TensorRTDetector(engine_path)

    try:
        print("\nRunning warm-up...")

        for index in range(3):
            result = detector.infer(TEST_IMAGE)

            print(
                f"Warm-up {index + 1}: "
                f"{result['inference_time_ms']:.3f} ms"
            )

        print("\n=== Xavier Inference Result ===")
        print(f"Image: {TEST_IMAGE.name}")
        print(
            f"Inference time: "
            f"{result['inference_time_ms']:.3f} ms"
        )
        print(
            f"Ships detected: "
            f"{len(result['detections'])}"
        )

        for detection in result["detections"]:
            print(
                detection["bbox"],
                detection["confidence"]
            )

    finally:
        detector.close()


if __name__ == "__main__":
    main()
