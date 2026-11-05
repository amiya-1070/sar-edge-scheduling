import requests
import statistics
import time

URL = "http://192.168.60.2:8000/infer"
IMAGE = "/home/amiyaun/Downloads/P0004_0_800_8189_8989.png"

times = []

with open(IMAGE, "rb") as f:
    image_bytes = f.read()

for i in range(31):
    start = time.perf_counter()

    response = requests.post(
        URL,
        files={
            "file": (
                "test.png",
                image_bytes,
                "image/png"
            )
        },
        data={
            "model": "m",
            "resolution": "640",
            "task_id": f"steady_m640_{i}"
        },
        timeout=120
    )

    response.raise_for_status()
    result = response.json()

    inference_ms = result["inference_time_ms"]
    rtt_ms = (time.perf_counter() - start) * 1000

    times.append(inference_ms)

    print(
        f"Request {i:02d}: "
        f"inference={inference_ms:.3f} ms | "
        f"RTT={rtt_ms:.3f} ms"
    )

    time.sleep(0.2)

measured = times[1:]  # Exclude first request

print("\nSTEADY-STATE SUMMARY")
print(f"Median: {statistics.median(measured):.3f} ms")
print(f"Mean:   {statistics.mean(measured):.3f} ms")
print(f"SD:     {statistics.stdev(measured):.3f} ms")
print(f"Min:    {min(measured):.3f} ms")
print(f"Max:    {max(measured):.3f} ms")
