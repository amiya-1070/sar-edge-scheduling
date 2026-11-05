import argparse
import csv
import time
import uuid
from pathlib import Path

import requests


IMAGE_DIR = IMAGE_DIR = Path.home() / "sar-edge-scheduling" / "holdout"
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--min-quality", type=float, default=0.50)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.interval < 0:
        parser.error("--interval cannot be negative")

    if not 0 <= args.min_quality <= 1:
        parser.error("--min-quality must be between 0 and 1")

    images = get_images(IMAGE_DIR)

    if args.limit > 0:
        images = images[:args.limit]

    if not images:
        raise SystemExit(f"No supported images found in {IMAGE_DIR}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS_DIR / f"stream_{timestamp}.csv"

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
        "detection_count",
        "fallback_used",
        "error",
    ]

    successful = 0
    failed = 0
    run_start = time.perf_counter()

    print(f"Image source: {IMAGE_DIR}")
    print(f"Images: {len(images)}")
    print(f"Minimum quality: {args.min_quality}")
    print(f"Submission interval: {args.interval}s")
    print(f"Results: {csv_path}")
    print("-" * 75)

    with csv_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()

        for index, image_path in enumerate(images, start=1):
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
                            "min_map50_95": args.min_quality,
                            "task_id": task_id,
                        },
                        timeout=120,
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

                successful += 1

                print(
                    f"[{index:03d}/{len(images)}] "
                    f"{image_path.name} | "
                    f"{result.get('device')} | "
                    f"{result.get('model')}{result.get('resolution')} | "
                    f"{result.get('inference_time_ms')} ms | "
                    f"{result.get('detection_count')} detections"
                )

            except Exception as exc:
                failed += 1
                row["error"] = str(exc)

                print(
                    f"[{index:03d}/{len(images)}] "
                    f"{image_path.name} | FAILED: {exc}"
                )

            writer.writerow(row)
            csv_file.flush()

            elapsed = time.perf_counter() - request_start

            if index < len(images) and args.interval > elapsed:
                time.sleep(args.interval - elapsed)

    total_time = time.perf_counter() - run_start

    print("\n" + "=" * 75)
    print("STREAM COMPLETED")
    print(f"Total images: {len(images)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total duration: {total_time:.2f}s")
    print(f"Average processing rate: {len(images) / total_time:.2f} images/s")
    print(f"CSV results: {csv_path}")


if __name__ == "__main__":
    main()
