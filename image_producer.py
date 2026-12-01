import argparse
import csv
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


IMAGE_DIR = Path.home() / "sar-edge-scheduling" / "holdout"
SCHEDULER_URL = "http://127.0.0.1:9000/infer"
RESULTS_DIR = Path(__file__).parent / "results" / "streaming"

SUPPORTED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".tif", ".tiff"
}


def get_images(directory):
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def process_image(index, image_path, min_quality):
    task_id = f"stream_{uuid.uuid4().hex[:12]}"
    request_start = time.perf_counter()

    row = {
        "task_id": task_id,
        "image_name": image_path.name,
        "status": "failed",
        "error": "",
    }

    try:
        with image_path.open("rb") as image_file:
            response = requests.post(
                SCHEDULER_URL,
                files={
                    "file": (
                        image_path.name,
                        image_file,
                        "application/octet-stream",
                    )
                },
                data={
                    "min_map50_95": min_quality,
                    "task_id": task_id,
                },
                timeout=180,
            )

        response.raise_for_status()
        result = response.json()

        row.update({
            "status": "success",
            "device": result.get("device"),
            "model": result.get("model"),
            "resolution": result.get("resolution"),
            "quality_map50_95": result.get("quality_map50_95"),
            "predicted_finish_ms": result.get("predicted_finish_ms"),
            "inference_time_ms": result.get("inference_time_ms"),
            "scheduler_round_trip_ms": result.get("scheduler_round_trip_ms"),
            "detection_count": result.get("detection_count"),
            "fallback_used": result.get("fallback_used"),
        })

    except Exception as exc:
        row["error"] = str(exc)

    row["client_elapsed_ms"] = round(
        (time.perf_counter() - request_start) * 1000, 3
    )

    return index, row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-quality", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--interval", type=float, default=0.0)
    args = parser.parse_args()

    if not 0 <= args.min_quality <= 1:
        parser.error("--min-quality must be between 0 and 1")

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    if args.interval < 0:
        parser.error("--interval cannot be negative")

    images = get_images(IMAGE_DIR)

    if args.limit > 0:
        images = images[:args.limit]

    if not images:
        raise SystemExit(f"No supported images found in {IMAGE_DIR}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS_DIR / "demo_30_images.csv"

    fields = [
        "task_id",
        "image_name",
        "status",
        "device",
        "model",
        "resolution",
        "quality_map50_95",
        "predicted_finish_ms",
        "inference_time_ms",
        "scheduler_round_trip_ms",
        "client_elapsed_ms",
        "detection_count",
        "fallback_used",
        "error",
    ]

    print(f"Image source: {IMAGE_DIR}")
    print(f"Images: {len(images)}")
    print(f"Minimum quality: {args.min_quality}")
    print(f"Concurrent workers: {args.workers}")
    print(f"Submission interval: {args.interval}s")
    print(f"Results: {csv_path}")
    print("-" * 75)

    run_start = time.perf_counter()
    successful = 0
    failed = 0
    device_counts = Counter()

    with csv_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()

        with ThreadPoolExecutor(max_workers=args.workers) as executor:

            futures = []

            for index, image_path in enumerate(images, start=1):
                future = executor.submit(
                    process_image,
                    index,
                    image_path,
                    args.min_quality,
                )
                futures.append(future)

                if args.interval > 0:
                    time.sleep(args.interval)

            for future in as_completed(futures):
                index, row = future.result()

                writer.writerow(row)
                csv_file.flush()

                if row["status"] == "success":
                    successful += 1
                    device_counts[row["device"]] += 1

                    print(
                        f"[{index:03d}/{len(images)}] "
                        f"{row['image_name']} | "
                        f"{row['device']} | "
                        f"{row['model']}{row['resolution']} | "
                        f"{row['inference_time_ms']} ms | "
                        f"{row['detection_count']} detections"
                    )
                else:
                    failed += 1
                    print(
                        f"[{index:03d}/{len(images)}] "
                        f"{row['image_name']} | FAILED: {row['error']}"
                    )

    total_time = time.perf_counter() - run_start

    print("\n" + "=" * 75)
    print("STREAM COMPLETED")
    print(f"Total images: {len(images)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total duration: {total_time:.2f}s")
    print(f"Average throughput: {successful / total_time:.2f} images/s")
    print("\nDevice distribution:")

    for device, count in device_counts.items():
        print(f"  {device}: {count} tasks ({count / max(successful, 1) * 100:.1f}%)")

    print(f"\nCSV results: {csv_path}")


if __name__ == "__main__":
    main()
