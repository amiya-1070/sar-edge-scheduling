import time
import uuid
import threading
from pathlib import Path
import mimetypes
import requests
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from starlette.concurrency import run_in_threadpool


app = FastAPI(title="SAR Edge Scheduler")

# --------------------------------------------------
# DEVICE CONFIGURATION
# --------------------------------------------------

NODES = {
    "orin-nx": {
        "url": "http://192.168.50.2:8000",
        "available_configs": set(),
        "reservations": {},
        "online": False
    },
    "xavier-nx": {
        "url": "http://192.168.60.2:8000",
        "available_configs": set(),
        "reservations": {},
        "online": False
    }
}

# --------------------------------------------------
# MODEL QUALITY PROFILES
# mAP50-95 values from quality.csv
# --------------------------------------------------

QUALITY = {
    ("n", 320): 0.484559,
    ("n", 480): 0.607598,
    ("n", 640): 0.658799,
    ("n", 800): 0.652986,

    ("s", 320): 0.507171,
    ("s", 480): 0.639680,
    ("s", 640): 0.684543,
    ("s", 800): 0.648175,

    ("m", 320): 0.512973,
    ("m", 480): 0.645000,
    ("m", 640): 0.691034,
    ("m", 800): 0.656302
}

# --------------------------------------------------
# LATENCY PROFILES (milliseconds)
# --------------------------------------------------

LATENCY = {
    "orin-nx": {
        ("n", 320): 7.961,
        ("n", 480): 11.862,
        ("n", 640): 19.654,
        ("n", 800): 24.679,

        ("s", 320): 12.863,
        ("s", 480): 20.443,
        ("s", 640): 27.290,
        ("s", 800): 26.473,

        ("m", 320): 27.677,
        ("m", 480): 30.377,
        ("m", 640): 35.582,
        ("m", 800): 43.171,
    },

    "xavier-nx": {
        ("n", 320): 26.447,
        ("n", 480): 28.108,
        ("n", 640): 28.085,
        ("n", 800): 31.116,

        ("s", 320): 12.021,
        ("s", 480): 19.526,
        ("s", 640): 22.941,
        ("s", 800): 31.221,

        ("m", 320): 15.662,
        ("m", 480): 23.727,
        ("m", 640): 34.341,
        ("m", 800): 49.010,
    }
}


COMMUNICATION_MS = {
    "orin-nx": 5.0,
    "xavier-nx": 5.0
}



# --------------------------------------------------
# SYNCHRONIZATION
# --------------------------------------------------

scheduler_lock = threading.RLock()


# --------------------------------------------------
# DEVICE DISCOVERY
# --------------------------------------------------

def refresh_nodes():
    for name, node in NODES.items():
        try:
            response = requests.get(
                f"{node['url']}/health",
                timeout=2
            )

            response.raise_for_status()
            data = response.json()

            node["online"] = data.get("status") == "online"

            node["available_configs"] = {
                (
                    item["model"],
                    int(item["resolution"])
                )
                for item in data.get("available_configs", [])
            }

        except requests.RequestException:
            node["online"] = False
            node["available_configs"] = set()


# --------------------------------------------------
# CANDIDATE GENERATION
# --------------------------------------------------
# --------------------------------------------------
# RESERVE NODE CAPACITY
# --------------------------------------------------

def rebuild_reservations(node):
    """Recalculate queued reservation times while preserving active work."""
    now = time.monotonic()

    reservations = node["reservations"]
    ordered = sorted(
        reservations.items(),
        key=lambda item: item[1]["start"]
    )

    previous_finish = now

    for reservation_id, reservation in ordered:
        old_start = reservation["start"]
        old_finish = reservation["finish"]

        # A reservation that has already started keeps its original
        # estimated finish time. Queued reservations are shifted as needed.
        if old_start <= now:
            new_start = old_start
            new_finish = max(old_finish, now)
        else:
            new_start = max(previous_finish, now)
            new_finish = new_start + reservation["service_time"]

        reservation["start"] = new_start
        reservation["finish"] = new_finish
        previous_finish = new_finish


def get_candidates(min_map50_95):
    candidates = []
    now = time.monotonic()

    with scheduler_lock:
        for node_name, node in NODES.items():

            if not node["online"]:
                continue

            rebuild_reservations(node)

            reservations = node["reservations"].values()

            node_available_at = max(
                [now] + [
                    reservation["finish"]
                    for reservation in reservations
                ]
            )

            queue_delay_ms = max(
                0.0,
                (node_available_at - now) * 1000.0
            )

            for config in node["available_configs"]:

                model, resolution = config

                quality = QUALITY.get(config)
                latency = LATENCY.get(node_name, {}).get(config)

                if quality is None or latency is None:
                    continue

                if quality < min_map50_95:
                    continue

                communication = COMMUNICATION_MS[node_name]

                service_time_ms = latency + communication

                candidates.append({
                    "device": node_name,
                    "model": model,
                    "resolution": resolution,
                    "quality": quality,
                    "estimated_inference_ms": latency,
                    "estimated_communication_ms": communication,
                    "estimated_queue_ms": queue_delay_ms,
                    "predicted_finish_ms": (
                        queue_delay_ms + service_time_ms
                    )
                })

    candidates.sort(
        key=lambda item: item["predicted_finish_ms"]
    )

    return candidates


def reserve_node(candidate):
    node_name = candidate["device"]

    service_time_ms = (
        candidate["estimated_inference_ms"]
        + candidate["estimated_communication_ms"]
    )

    service_time = service_time_ms / 1000.0
    reservation_id = str(uuid.uuid4())

    with scheduler_lock:
        node = NODES[node_name]

        rebuild_reservations(node)

        now = time.monotonic()

        previous_finish = max(
            [now] + [
                reservation["finish"]
                for reservation in node["reservations"].values()
            ]
        )

        start = previous_finish
        finish = start + service_time

        node["reservations"][reservation_id] = {
            "start": start,
            "finish": finish,
            "service_time": service_time
        }

    return reservation_id


def release_node(node_name, reservation_id):
    with scheduler_lock:
        node = NODES[node_name]

        node["reservations"].pop(
            reservation_id,
            None
        )

        rebuild_reservations(node)




def update_profiles(
    node_name,
    config,
    measured_inference_ms,
    measured_round_trip_ms
):
	pass

# --------------------------------------------------
# INFERENCE DISPATCH
# --------------------------------------------------

def dispatch_inference(
    image_bytes,
    image_name,
    task_id,
    min_map50_95
):
    refresh_nodes()

    with scheduler_lock:
        candidates = get_candidates(min_map50_95)

        if not candidates:
            raise HTTPException(
                status_code=503,
                detail="No online node has a suitable configuration"
            )
        first_reservation_id = reserve_node(candidates[0])

    attempted = set()
    errors = []

    for candidate in candidates:

        node_name = candidate["device"]
        config = (
            candidate["model"],
            candidate["resolution"]
        )

        if (node_name, config) in attempted:
            continue

        attempted.add((node_name, config))

        if candidate is candidates[0]:
            reservation_id = first_reservation_id
        else:
            with scheduler_lock:
                reservation_id = reserve_node(candidate)

        node_url = NODES[node_name]["url"]

        request_started = time.perf_counter()

        try:
            response = requests.post(
                f"{node_url}/infer",
                files={
                    "file": (
                        image_name,
                        image_bytes,
                        mimetypes.guess_type(image_name)[0]
                        or "application/octet-stream"
                    )
                },
                data={
                    "model": candidate["model"],
                    "resolution": candidate["resolution"],
                    "task_id": task_id
                },
                timeout=120
            )

            response.raise_for_status()
            result = response.json()

            round_trip_ms = (
                time.perf_counter() - request_started
            ) * 1000.0

            inference_ms = float(
                result["inference_time_ms"]
            )

            update_profiles(
                node_name,
                config,
                inference_ms,
                round_trip_ms
            )

            return {
                "task_id": task_id,
                "scheduler": "central-laptop",
                "device": result["device"],
                "model": result["model"],
                "resolution": result["resolution"],
                "image_name": result["image_name"],
                "image_width": result["image_width"],
                "image_height": result["image_height"],
                "quality_map50_95": candidate["quality"],
                "predicted_finish_ms": round(
                    candidate["predicted_finish_ms"],
                    3
                ),
                "inference_time_ms": inference_ms,
                "scheduler_round_trip_ms": round(
                    round_trip_ms,
                    3
                ),
                "non_inference_overhead_ms": round(
                    max(0.0, round_trip_ms - inference_ms),
                    3
                ),
                "detection_count": result["detection_count"],
                "detections": result["detections"],
                "fallback_used": len(attempted) > 1
            }

        except requests.RequestException as error:
            errors.append(
                f"{node_name}: {str(error)}"
            )

        except (KeyError, ValueError) as error:
            errors.append(
                f"{node_name}: invalid worker response: {str(error)}"
            )

        finally:
            release_node(node_name, reservation_id)

    raise HTTPException(
        status_code=502,
        detail={
            "message": "All candidate inference attempts failed",
            "errors": errors
        }
    )
# -------------------------------------------------
# SCHEDULER HEALTH
# --------------------------------------------------

@app.get("/health")
def health():
    refresh_nodes()

    return {
        "status": "online",
        "scheduler": "central-laptop",
        "nodes": {
            name: {
                "online": node["online"],
                "available_configs": [
                    {
                        "model": model,
                        "resolution": resolution
                    }
                    for model, resolution in sorted(
                        node["available_configs"]
                    )
                ]
            }
            for name, node in NODES.items()
        }
    }


# --------------------------------------------------
# SCHEDULED INFERENCE ENDPOINT
# --------------------------------------------------

@app.post("/infer")
async def infer(
    file: UploadFile = File(...),
    min_map50_95: float = Form(0.60),
    task_id: str = Form(default=None)
):
    if not 0.0 <= min_map50_95 <= 1.0:
        raise HTTPException(
            status_code=400,
            detail="min_map50_95 must be between 0 and 1"
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty"
        )

    if len(image_bytes) > 25 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 25 MB limit"
        )

    task_id = task_id or str(uuid.uuid4())

    return await run_in_threadpool(
        dispatch_inference,
        image_bytes,
        file.filename or "image.png",
        task_id,
        min_map50_95
    )
    
@app.get("/debug/state")
def debug_state():
    with scheduler_lock:
        now = time.monotonic()

        return {
            "communication_ms": COMMUNICATION_MS,
            "latency": {
                node: {
                    f"{model}_{resolution}": value
                    for (model, resolution), value in configs.items()
                }
                for node, configs in LATENCY.items()
            },
            "reservations": {
                name: {
                    reservation_id: {
                        "start_in_ms": round(
                            (r["start"] - now) * 1000, 3
                        ),
                        "finish_in_ms": round(
                            (r["finish"] - now) * 1000, 3
                        ),
                        "service_time_ms": round(
                            r["service_time"] * 1000, 3
                        )
                    }
                    for reservation_id, r in node["reservations"].items()
                }
                for name, node in NODES.items()
            }
        }
