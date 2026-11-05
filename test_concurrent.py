import time
import uuid
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

SCHEDULER_URL = "http://127.0.0.1:9000/infer"

IMAGE = "/home/amiyaun/Downloads/P0004_0_800_8189_8989.png"

NUM_TASKS = 8
MIN_QUALITY = 0.50


def submit_task(index):

    task_id = f"concurrent_{index:03d}_{uuid.uuid4().hex[:8]}"

    started = time.perf_counter()

    try:
        with open(IMAGE, "rb") as image:
            response = requests.post(
                SCHEDULER_URL,
                files={
                    "file": (
                        IMAGE.split("/")[-1],
                        image,
                        "image/png"
                    )
                },
                data={
                    "min_map50_95": MIN_QUALITY,
                    "task_id": task_id
                },
                timeout=180
            )

        response.raise_for_status()

        result = response.json()

        elapsed = (time.perf_counter() - started) * 1000

        return {
            "task_id": task_id,
            "status": "SUCCESS",
            "device": result["device"],
            "model": result["model"],
            "resolution": result["resolution"],
            "queue_wait_ms": result["queue_wait_ms"],
            "inference_ms": result["inference_time_ms"],
            "total_ms": result["total_completion_time_ms"],
            "client_elapsed_ms": round(elapsed, 2)
        }

    except Exception as error:
        return {
            "task_id": task_id,
            "status": "FAILED",
            "error": str(error)
        }


print(f"Submitting {NUM_TASKS} tasks concurrently...")

start = time.perf_counter()

with ThreadPoolExecutor(max_workers=NUM_TASKS) as executor:

    futures = [
        executor.submit(submit_task, i)
        for i in range(NUM_TASKS)
    ]

    for future in as_completed(futures):
        print(future.result())

print(
    f"\nTotal experiment duration: "
    f"{time.perf_counter() - start:.2f} seconds"
)
