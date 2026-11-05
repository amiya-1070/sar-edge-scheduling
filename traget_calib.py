import csv
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

NODES = {
    "orin-nx": "http://192.168.50.2:8000",
    "xavier-nx": "http://192.168.60.2:8000",
}

IMAGE = Path.home() / "Downloads/P0004_0_800_8189_8989.png"

MODELS = ("n", "s", "m")
RESOLUTIONS = (320, 480, 640, 800)

WARMUPS = 3
REPEATS = 10
TIMEOUT = 300

OUTPUT_DIR = Path("results/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = OUTPUT_DIR / "calibration_full_raw.csv"
SUMMARY_FILE = OUTPUT_DIR / "calibration_full_summary.csv"

session = requests.Session()

raw_results = []
summary_results = []

if not IMAGE.is_file():
    raise SystemExit(f"Test image not found: {IMAGE}")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def check_nodes():
    print("Checking inference servers...")

    for node, url in NODES.items():
        response = session.get(f"{url}/health", timeout=15)
        response.raise_for_status()

        health = response.json()

        available = {
            (item["model"], int(item["resolution"]))
            for item in health["available_configs"]
        }

        expected = {
            (model, resolution)
            for model in MODELS
            for resolution in RESOLUTIONS
        }

        missing = expected - available

        if missing:
            raise SystemExit(
                f"{node} is missing configurations: {sorted(missing)}"
            )

        print(
            f"{node}: ONLINE | "
            f"{len(available)} configurations available"
        )


def save_raw():
    if not raw_results:
        return

    fields = list(raw_results[0].keys())

    with RAW_FILE.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(raw_results)


def save_summary():
    if not summary_results:
        return

    fields = list(summary_results[0].keys())

    with SUMMARY_FILE.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_results)


def run_request(node, url, model, resolution, iteration, phase):
    task_id = f"full_{node}_{model}_{resolution}_{phase}_{iteration}"

    start = time.perf_counter()

    try:
        with IMAGE.open("rb") as image_file:
            response = session.post(
                f"{url}/infer",
                files={
                    "file": (
                        IMAGE.name,
                        image_file,
                        "image/png",
                    )
                },
                data={
                    "model": model,
                    "resolution": str(resolution),
                    "task_id": task_id,
                },
                timeout=TIMEOUT,
            )

        rtt_ms = (time.perf_counter() - start) * 1000
        response.raise_for_status()

        payload = response.json()

        inference_ms = float(payload["inference_time_ms"])
        detections = payload.get("detections", [])

        result = {
            "timestamp_utc": timestamp(),
            "device": node,
            "model": model,
            "resolution": resolution,
            "phase": phase,
            "iteration": iteration,
            "task_id": task_id,
            "status": "success",
            "inference_time_ms": round(inference_ms, 3),
            "round_trip_ms": round(rtt_ms, 3),
            "detection_count": len(detections),
            "error": "",
        }

        return result

    except Exception as error:
        rtt_ms = (time.perf_counter() - start) * 1000

        return {
            "timestamp_utc": timestamp(),
            "device": node,
            "model": model,
            "resolution": resolution,
            "phase": phase,
            "iteration": iteration,
            "task_id": task_id,
            "status": "failed",
            "inference_time_ms": "",
            "round_trip_ms": round(rtt_ms, 3),
            "detection_count": "",
            "error": str(error),
        }


def calibrate(node, url, model, resolution):
    config = f"{model}_{resolution}"

    print(f"\n{'-' * 60}")
    print(f"{node} | {config}")
    print(f"{'-' * 60}")

    measurements = []
    rtt_measurements = []

    for iteration in range(1, WARMUPS + REPEATS + 1):

        phase = "warmup" if iteration <= WARMUPS else "measurement"

        sample_number = (
            iteration if phase == "warmup"
            else iteration - WARMUPS
        )

        result = run_request(
            node,
            url,
            model,
            resolution,
            sample_number,
            phase,
        )

        raw_results.append(result)

        if result["status"] == "success":

            inference_ms = result["inference_time_ms"]
            rtt_ms = result["round_trip_ms"]

            if phase == "warmup":
                print(
                    f"Warm-up {sample_number}: "
                    f"{inference_ms:.3f} ms"
                )
            else:
                measurements.append(inference_ms)
                rtt_measurements.append(rtt_ms)

                print(
                    f"Sample {sample_number:02d}: "
                    f"inference={inference_ms:.3f} ms | "
                    f"RTT={rtt_ms:.3f} ms"
                )

        else:
            print(
                f"FAILED {phase} {sample_number}: "
                f"{result['error']}"
            )

        # Persist measurements immediately, including failures.
        save_raw()

    if not measurements:
        print(f"ERROR: No successful measurements for {node} {config}")
        return

    summary = {
        "device": node,
        "model": model,
        "resolution": resolution,
        "warmups_requested": WARMUPS,
        "measurements_requested": REPEATS,
        "measurements_successful": len(measurements),
        "measurements_failed": REPEATS - len(measurements),
        "median_inference_ms": round(
            statistics.median(measurements), 3
        ),
        "mean_inference_ms": round(
            statistics.mean(measurements), 3
        ),
        "stdev_inference_ms": round(
            statistics.stdev(measurements), 3
        ) if len(measurements) > 1 else 0,
        "min_inference_ms": round(min(measurements), 3),
        "max_inference_ms": round(max(measurements), 3),
        "median_rtt_ms": round(
            statistics.median(rtt_measurements), 3
        ),
        "samples_ms": ";".join(
            f"{value:.3f}" for value in measurements
        ),
    }

    summary_results.append(summary)
    save_summary()

    print(
        f"\nRESULT: median={summary['median_inference_ms']:.3f} ms | "
        f"mean={summary['mean_inference_ms']:.3f} ms | "
        f"SD={summary['stdev_inference_ms']:.3f} ms | "
        f"successful={len(measurements)}/{REPEATS}"
    )


# Verify both nodes before starting.
check_nodes()

print("\nStarting full calibration.")
print(f"Image: {IMAGE}")
print(f"Warm-ups: {WARMUPS}")
print(f"Measured requests: {REPEATS}")
print(f"Total configurations: {len(NODES) * len(MODELS) * len(RESOLUTIONS)}")

for node, url in NODES.items():

    print(f"\n{'=' * 65}")
    print(f"CALIBRATING {node.upper()}")
    print(f"{'=' * 65}")

    for model in MODELS:
        for resolution in RESOLUTIONS:
            calibrate(node, url, model, resolution)

print(f"\n{'=' * 65}")
print("FULL CALIBRATION COMPLETE")
print(f"{'=' * 65}")

print(f"Raw measurements: {RAW_FILE.resolve()}")
print(f"Summary: {SUMMARY_FILE.resolve()}")

print(
    f"Successful measured requests: "
    f"{sum(int(r['measurements_successful']) for r in summary_results)}"
)

print(
    f"Failed measured requests: "
    f"{sum(int(r['measurements_failed']) for r in summary_results)}"
)
