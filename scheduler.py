import time
import uuid
import asyncio
import threading
import mimetypes
import requests

from contextlib import asynccontextmanager
from fastapi import (
    FastAPI, UploadFile, File, Form, HTTPException
)
from starlette.concurrency import run_in_threadpool


# --------------------------------------------------
# DEVICE CONFIGURATION
# --------------------------------------------------

NODES = {
    "orin-nx": {
        "url": "http://192.168.50.2:8000",
        "available_configs": set(),
        "online": False,
        "busy": False,
        "active_tasks": 0,
        "max_active_tasks": 0,
        "completed_tasks": 0,
        "failed_attempts": 0,
        "total_inference_ms": 0.0,
        "total_http_ms": 0.0,
        "total_busy_ms": 0.0,
        "busy_since": None
    },
    "xavier-nx": {
        "url": "http://192.168.60.2:8000",
        "available_configs": set(),
        "online": False,
        "busy": False,
        "active_tasks": 0,
        "max_active_tasks": 0,
        "completed_tasks": 0,
        "failed_attempts": 0,
        "total_inference_ms": 0.0,
        "total_http_ms": 0.0,
        "total_busy_ms": 0.0,
        "busy_since": None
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
# CALIBRATED INFERENCE LATENCY (milliseconds)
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
        ("m", 800): 43.171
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
        ("m", 800): 49.010
    }
}

# Preferred quality when the system is lightly loaded.
PREFERRED_QUALITY = 0.65

# Number of active and pending tasks at which the scheduler
# considers the system fully loaded.
LOAD_SATURATION_TASKS = 4


COMMUNICATION_MS = {
    "orin-nx": 5.0,
    "xavier-nx": 5.0
}


# --------------------------------------------------
# QUEUE CONFIGURATION
# --------------------------------------------------

MAX_PENDING_TASKS = 100
HEALTH_REFRESH_INTERVAL = 2.0

central_queue = asyncio.Queue(maxsize=MAX_PENDING_TASKS)

worker_queues = {
    name: asyncio.Queue()
    for name in NODES
}

scheduler_started_monotonic = time.monotonic()

task_registry = {}

node_state_changed = asyncio.Event()

scheduler_lock = threading.RLock()

dispatcher_task = None
worker_tasks = []

last_health_refresh = 0.0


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


async def refresh_nodes_if_needed(force=False):
    global last_health_refresh

    now = time.monotonic()

    if (
        force
        or now - last_health_refresh >= HEALTH_REFRESH_INTERVAL
    ):
        await run_in_threadpool(refresh_nodes)
        last_health_refresh = time.monotonic()


# --------------------------------------------------
# CANDIDATE GENERATION
# --------------------------------------------------

def get_candidates(task):
    candidates = []

    min_quality = task["min_quality"]
    attempted_nodes = set(task["attempted_nodes"])

    with scheduler_lock:
        online_nodes = {
            name: node
            for name, node in NODES.items()
            if node["online"] and name not in attempted_nodes
        }

        active_nodes = sum(
            1 for node in NODES.values()
            if node["busy"]
        )

        available_configs = {
            node_name: list(node["available_configs"])
            for node_name, node in online_nodes.items()
        }

    queued_tasks = central_queue.qsize()

    system_load = active_nodes + queued_tasks + 1

    load_pressure = min(
        1.0,
        system_load / LOAD_SATURATION_TASKS
    )

    preferred_quality = max(
        min_quality,
        PREFERRED_QUALITY
    )

    target_quality = (
        min_quality
        + (preferred_quality - min_quality)
        * (1.0 - load_pressure)
    )

    for node_name, configs in available_configs.items():

        for config in configs:

            model, resolution = config

            quality = QUALITY.get(config)
            latency = LATENCY.get(node_name, {}).get(config)

            if quality is None or latency is None:
                continue

            # Hard quality constraint.
            if quality < min_quality:
                continue

            communication = COMMUNICATION_MS[node_name]

            candidates.append({
                "device": node_name,
                "model": model,
                "resolution": resolution,
                "quality": quality,
                "estimated_inference_ms": latency,
                "estimated_communication_ms": communication,
                "predicted_finish_ms": latency + communication,
                "load_pressure": load_pressure,
                "target_quality": target_quality
            })

    return candidates

# --------------------------------------------------
# CENTRAL DISPATCHER
# --------------------------------------------------

async def dispatch_loop():

    while True:
        task = await central_queue.get()

        try:
            while True:

                await refresh_nodes_if_needed()

                candidates = get_candidates(task)

                if not candidates:

                    all_nodes_online = all(
                        node["online"]
                        for node in NODES.values()
                    )

                    if all_nodes_online:

                        task["status"] = "FAILED"
                        task["error"] = (
                            "No remaining online node has a suitable "
                            "configuration for this task"
                        )

                        if not task["future"].done():
                            task["future"].set_exception(
                                HTTPException(
                                    status_code=503,
                                    detail=task["error"]
                                )
                            )

                        break

                else:

                    target_quality = candidates[0]["target_quality"]

                    preferred_candidates = [
                        candidate
                        for candidate in candidates
                        if candidate["quality"] >= target_quality
                    ]

                    # Relax the preferred quality target if necessary,
                    # but never relax the task's hard quality constraint.
                    eligible_candidates = (
                        preferred_candidates
                        if preferred_candidates
                        else candidates
                    )

                    idle_candidates = [
                        candidate
                        for candidate in eligible_candidates
                        if not NODES[candidate["device"]]["busy"]
                    ]

                    if idle_candidates:

                        selected = min(
                            idle_candidates,
                            key=lambda item: item["predicted_finish_ms"]
                        )

                        node_name = selected["device"]

                        NODES[node_name]["busy"] = True

                        now = time.monotonic()

                        if task["first_assigned_at"] is None:
                            task["first_assigned_at"] = now
                            task["queue_wait_ms"] = (
                                now - task["arrival_time"]
                            ) * 1000.0

                        else:
                            task["retry_wait_ms"] += (
                                now - task["last_requeued_at"]
                            ) * 1000.0

                        assigned_monotonic = time.monotonic()

                        attempt = {
                            "device": node_name,
                            "model": selected["model"],
                            "resolution": selected["resolution"],
                            "assigned_at": time.time(),
                            "assigned_monotonic": assigned_monotonic,
                            "worker_started_monotonic": None,
                            "request_started_monotonic": None,
                            "request_finished_monotonic": None,
                            "worker_finished_monotonic": None,
                            "worker_queue_wait_ms": None,
                            "worker_service_ms": None,
                            "http_round_trip_ms": None,
                            "inference_time_ms": None,
                            "status": "ASSIGNED"
                        }

                        task["attempts"].append(attempt)
                        task["current_attempt"] = attempt

                        task["assigned_node"] = node_name

                        task["assigned_config"] = {
                            "model": selected["model"],
                            "resolution": selected["resolution"]
                        }

                        task["status"] = "ASSIGNED"


                        
                        task["predicted_finish_ms"] = selected["predicted_finish_ms"]

                        task["estimated_total_time_ms"] = (
                            task["queue_wait_ms"]
                            + selected["predicted_finish_ms"]
                        )

                        task["assignment_history"].append({
                            "device": node_name,
                            "model": selected["model"],
                            "resolution": selected["resolution"],
                            "quality": selected["quality"],
                            "target_quality": selected["target_quality"],
                            "load_pressure": selected["load_pressure"],
                            "assigned_at": time.time()
                        })

                        await worker_queues[node_name].put({
                            "task": task,
                            "candidate": selected
                        })

                        break

                # No suitable idle node currently available.
                node_state_changed.clear()

                # Re-evaluate after clearing the event to avoid
                # missing a node becoming available.
                candidates = get_candidates(task)

                if candidates and any(
                    not NODES[candidate["device"]]["busy"]
                    for candidate in candidates
                ):
                    continue

                try:
                    await asyncio.wait_for(
                        node_state_changed.wait(),
                        timeout=HEALTH_REFRESH_INTERVAL
                    )

                except asyncio.TimeoutError:
                    pass

        finally:
            central_queue.task_done()

# --------------------------------------------------
# NODE WORKER
# --------------------------------------------------

async def node_worker(node_name):

    node_queue = worker_queues[node_name]
    node = NODES[node_name]

    while True:
        item = await node_queue.get()

        task = item["task"]
        candidate = item["candidate"]
        attempt = task["current_attempt"]

        worker_started = time.monotonic()

        node["active_tasks"] += 1
        node["max_active_tasks"] = max(
            node["max_active_tasks"],
            node["active_tasks"]
        )

        node["busy_since"] = worker_started

        attempt["worker_started_monotonic"] = worker_started
        attempt["worker_queue_wait_ms"] = (
            worker_started - attempt["assigned_monotonic"]
        ) * 1000.0

        try:
            task["status"] = "RUNNING"
            task["started_at"] = time.time()

            attempt["request_started_monotonic"] = time.monotonic()

            result = await run_in_threadpool(
                send_inference_request,
                node_name,
                candidate,
                task
            )

            request_finished = time.monotonic()

            round_trip_ms = (
                request_finished -
                attempt["request_started_monotonic"]
            ) * 1000.0

            inference_ms = float(result["inference_time_ms"])

            worker_finished = time.monotonic()

            worker_service_ms = (
                worker_finished - worker_started
            ) * 1000.0

            attempt["request_finished_monotonic"] = request_finished
            attempt["worker_finished_monotonic"] = worker_finished
            attempt["http_round_trip_ms"] = round_trip_ms
            attempt["worker_service_ms"] = worker_service_ms
            attempt["inference_time_ms"] = inference_ms
            attempt["status"] = "COMPLETED"

            node["completed_tasks"] += 1
            node["total_inference_ms"] += inference_ms
            node["total_http_ms"] += round_trip_ms

            completed_at = time.time()
            completed_monotonic = time.monotonic()

            task["status"] = "COMPLETED"
            task["completed_at"] = completed_at

            task["result"] = {
                "task_id": task["task_id"],
                "scheduler": "central-laptop",
                "device": result["device"],
                "model": result["model"],
                "resolution": result["resolution"],
                "image_name": result["image_name"],
                "image_width": result["image_width"],
                "image_height": result["image_height"],

                "quality_map50_95": candidate["quality"],

                "predicted_finish_ms": round(
                    task["predicted_finish_ms"],
                    3
                ),

                "queue_wait_ms": round(
                    task["queue_wait_ms"],
                    3
                ),

                "worker_queue_wait_ms": round(
                    attempt["worker_queue_wait_ms"],
                    3
                ),

                "retry_wait_ms": round(
                    task["retry_wait_ms"],
                    3
                ),

                "worker_service_ms": round(
                    worker_service_ms,
                    3
                ),

                "inference_time_ms": round(
                    inference_ms,
                    3
                ),

                "scheduler_round_trip_ms": round(
                    round_trip_ms,
                    3
                ),

                "non_inference_overhead_ms": round(
                    max(0.0, round_trip_ms - inference_ms),
                    3
                ),

                "total_completion_time_ms": round(
                    (completed_monotonic - task["arrival_time"]) * 1000.0,
                    3
                ),

                "detection_count": result["detection_count"],
                "detections": result["detections"],

                "fallback_used": len(task["attempted_nodes"]) > 0,

                "attempt_count": len(task["attempts"]),
                "attempts": [
                    {
                        key: value
                        for key, value in attempt_record.items()
                        if not key.endswith("_monotonic")
                    }
                    for attempt_record in task["attempts"]
                ]
            }

            if not task["future"].done():
                task["future"].set_result(task["result"])

        except Exception as error:

            node["failed_attempts"] += 1

            attempt["worker_finished_monotonic"] = time.monotonic()
            attempt["worker_service_ms"] = (
                attempt["worker_finished_monotonic"] - worker_started
            ) * 1000.0
            attempt["status"] = "FAILED"
            attempt["error"] = str(error)

            task["attempted_nodes"].add(node_name)

            task["errors"].append(
                f"{node_name}: {str(error)}"
            )

            task["status"] = "RETRYING"
            task["last_requeued_at"] = time.monotonic()

            try:
                central_queue.put_nowait(task)

            except asyncio.QueueFull:

                task["status"] = "FAILED"
                task["error"] = "Central queue is full during retry"

                if not task["future"].done():
                    task["future"].set_exception(
                        HTTPException(
                            status_code=503,
                            detail=task["error"]
                        )
                    )

        finally:

            worker_finished = time.monotonic()

            node["total_busy_ms"] += (
                worker_finished - worker_started
            ) * 1000.0

            node["active_tasks"] -= 1
            node["busy_since"] = None

            task["finished_at"] = (
                time.time()
                if task["status"] == "COMPLETED"
                else None
            )

            node["busy"] = False

            node_queue.task_done()

            node_state_changed.set()

# --------------------------------------------------
# HTTP INFERENCE REQUEST
# --------------------------------------------------

def send_inference_request(node_name, candidate, task):

    node_url = NODES[node_name]["url"]

    response = requests.post(
        f"{node_url}/infer",
        files={
            "file": (
                task["image_name"],
                task["image_bytes"],
                mimetypes.guess_type(task["image_name"])[0]
                or "application/octet-stream"
            )
        },
        data={
            "model": candidate["model"],
            "resolution": candidate["resolution"],
            "task_id": task["task_id"]
        },
        timeout=120
    )

    response.raise_for_status()

    result = response.json()

    required_fields = [
        "device",
        "model",
        "resolution",
        "image_name",
        "image_width",
        "image_height",
        "inference_time_ms",
        "detection_count",
        "detections"
    ]

    for field in required_fields:
        if field not in result:
            raise ValueError(
                f"Worker response missing field: {field}"
            )

    return result


# --------------------------------------------------
# APPLICATION LIFECYCLE
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app):

    global dispatcher_task
    global worker_tasks

    await refresh_nodes_if_needed(force=True)

    dispatcher_task = asyncio.create_task(
        dispatch_loop()
    )

    worker_tasks = [
        asyncio.create_task(node_worker(node_name))
        for node_name in NODES
    ]

    yield

    dispatcher_task.cancel()

    for worker in worker_tasks:
        worker.cancel()

    await asyncio.gather(
        dispatcher_task,
        *worker_tasks,
        return_exceptions=True
    )


app = FastAPI(
    title="SAR Edge Scheduler",
    lifespan=lifespan
)


# --------------------------------------------------
# TASK SUBMISSION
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

    if task_id in task_registry:
        raise HTTPException(
            status_code=409,
            detail="task_id already exists"
        )

    loop = asyncio.get_running_loop()
    future = loop.create_future()

    task = {
        "task_id": task_id,
        "image_name": file.filename or "image.png",
        "image_bytes": image_bytes,
        "min_quality": min_map50_95,

        "status": "QUEUED",

        "arrival_time": time.monotonic(),
        "submitted_at": time.time(),

        "first_assigned_at": None,
        "started_at": None,
        "completed_at": None,
        "finished_at": None,

        "queue_wait_ms": 0.0,
        "retry_wait_ms": 0.0,

        "assigned_node": None,
        "assigned_config": None,
        "predicted_finish_ms": None,

        "attempted_nodes": set(),
        "assignment_history": [],
        "attempts": [],
        "current_attempt": None,
        "errors": [],

        "future": future,
        "result": None,
    "error": None
    }
    task_registry[task_id] = task

    try:
        central_queue.put_nowait(task)

    except asyncio.QueueFull:
        task_registry.pop(task_id, None)

        raise HTTPException(
            status_code=503,
            detail="Central task queue is full"
        )

    # Wait for completion without cancelling the queued task
    # if the client disconnects.
    return await asyncio.shield(future)


# --------------------------------------------------
# TASK STATUS
# --------------------------------------------------

@app.get("/task/{task_id}")
def get_task_status(task_id: str):

    task = task_registry.get(task_id)

    if task is None:
        raise HTTPException(
            status_code=404,
            detail="Task not found"
        )

    return {
        "task_id": task_id,
        "status": task["status"],
        "assigned_node": task["assigned_node"],
        "assigned_config": task["assigned_config"],
        "min_quality": task["min_quality"],
        "queue_wait_ms": round(task["queue_wait_ms"], 3),
        "retry_wait_ms": round(task["retry_wait_ms"], 3),
        "assignment_history": task["assignment_history"],
        "attempts": [
			{
				key: value
				for key, value in attempt.items()
				if not key.endswith("_monotonic")
			}
			for attempt in task["attempts"]
		],
        "errors": task["errors"],
        "result": task["result"],
        "error": task["error"]
    }


# --------------------------------------------------
# QUEUE STATUS
# --------------------------------------------------

@app.get("/queue")
def queue_status():

    return {
        "central_queue_length": central_queue.qsize(),
        "maximum_queue_length": MAX_PENDING_TASKS,

        "nodes": {
			name: {
				"online": node["online"],
				"busy": node["busy"],
				"active_tasks": node["active_tasks"],
				"max_active_tasks": node["max_active_tasks"],
				"completed_tasks": node["completed_tasks"],
				"failed_attempts": node["failed_attempts"],
				"total_inference_ms": round(
				    node["total_inference_ms"], 3
				),
				"total_http_ms": round(
				    node["total_http_ms"], 3
				),
				"total_busy_ms": round(
				    node["total_busy_ms"], 3
				),
				"utilization_percent": round(
				    100.0 * node["total_busy_ms"] /
				    max(
				        1.0,
				        (time.monotonic() - scheduler_started_monotonic) * 1000.0
				    ),
				    2
				),
				"worker_queue_length": worker_queues[name].qsize(),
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
		},

        "task_counts": {
            status: sum(
                1
                for task in task_registry.values()
                if task["status"] == status
            )
            for status in [
                "QUEUED",
                "ASSIGNED",
                "RUNNING",
                "RETRYING",
                "COMPLETED",
                "FAILED"
            ]
        }
    }


# --------------------------------------------------
# SCHEDULER HEALTH
# --------------------------------------------------

@app.get("/health")
async def health():

    await refresh_nodes_if_needed(force=True)

    return {
        "status": "online",
        "scheduler": "central-laptop",

        "nodes": {
            name: {
                "online": node["online"],
                "busy": node["busy"],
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
# DEBUG STATE
# --------------------------------------------------

@app.get("/debug/state")
def debug_state():

    return {
        "communication_ms": COMMUNICATION_MS,
        "latency": {
            node: {
                f"{model}_{resolution}": value
                for (model, resolution), value in configs.items()
            }
            for node, configs in LATENCY.items()
        },
        "queue_length": central_queue.qsize(),
        "nodes": {
            name: {
                "online": node["online"],
                "busy": node["busy"],
                "worker_queue_length": worker_queues[name].qsize()
            }
            for name, node in NODES.items()
        }
    }
