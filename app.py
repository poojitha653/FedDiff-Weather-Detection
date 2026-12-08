"""
FedDiff - Privacy Preserving Object Detection Web Application
FastAPI Server & REST API
"""

import os
import shutil
import base64
import json
import time
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from feddiff_core.weather_detector import analyze_weather
from feddiff_core.inference import FedDiffInference
from feddiff_core.federated_engine import FederatedEngine, CLIENT_CONFIGS, TEST_BENCHMARKS

app = FastAPI(
    title="FedDiff - Privacy Preserving Object Detection",
    description="Federated Learning System for Object Detection Across Adverse Weather Conditions",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("models", exist_ok=True)
os.makedirs("static", exist_ok=True)
os.makedirs("samples", exist_ok=True)
os.makedirs("uploads", exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/samples", StaticFiles(directory="samples"), name="samples")

inference_engine = FedDiffInference(models_dir="models")
federated_engine = FederatedEngine(models_dir="models")

# State for ongoing federated training round
training_state = {
    "is_training": False,
    "current_round": 0,
    "current_step": "Idle",
    "status_message": "Idle",
    "progress_percent": 0,
    "logs": ["[Ready] Decentralized Federated Server online. Ready for communication rounds."]
}


@app.get("/")
def read_root():
    """Serves the main application UI."""
    return FileResponse("static/index.html")


@app.get("/api/status")
def get_status():
    """Returns application status, dataset metrics, and federated server state."""
    history = federated_engine.load_history()
    manifest_path = "data/federated/manifest.json"
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            manifest = json.load(f)

    return {
        "status": "online",
        "latest_round": history.get("latest_round", 0),
        "total_rounds": len(history.get("rounds", [])),
        "dataset_split": manifest.get("split_ratio", "4:1 (80% Train : 20% Test)"),
        "train_image_count": manifest.get("train_image_count", 80),
        "test_image_count": manifest.get("test_image_count", 25),
        "clients": CLIENT_CONFIGS,
        "is_training": training_state["is_training"],
        "training_state": training_state
    }


@app.get("/api/pipeline")
def get_pipeline():
    """Returns the complete ML and Federated Learning pipeline metadata for interactive demonstration."""
    return {
        "pipeline_name": "FedDiff Privacy-Preserving Adverse Weather Object Detection Pipeline",
        "objective": "Cross-weather object detection via decentralized Federated Learning without raw image sharing.",
        "stages": [
            {
                "step": 1,
                "title": "Dataset Ingestion & Verification",
                "category": "Data Engineering",
                "summary": "Ingestion of Pascal VOC 2007 dataset (5,011 images, 20 object classes). XML bounding box annotations are normalized to YOLO [class_id, xc, yc, w, h] format.",
                "formula": "x_{center} = \\frac{x_{min} + x_{max}}{2 \\cdot W}, \\quad y_{center} = \\frac{y_{min} + y_{max}}{2 \\cdot H}",
                "input": "Pascal VOC 2007 (Annotations/*.xml, JPEGImages/*.jpg)",
                "output": "Standardized YOLO labels (.txt) and index catalog",
                "privacy_impact": "Data remains strictly local to clients during federated execution."
            },
            {
                "step": 2,
                "title": "Stratified 4:1 Train/Test Partitioning",
                "category": "Data Engineering",
                "summary": "Splits dataset into 80% training and 20% testing sets per class. Preserves balanced representation for rare and common classes alike.",
                "formula": "\\text{Ratio} = 4:1 \\quad (N_{train} = 0.8 N, \\quad N_{test} = 0.2 N)",
                "input": "Full VOC dataset catalog",
                "output": "Stratified Train Pool & Test Pool",
                "privacy_impact": "Test benchmarks are held out centrally for objective evaluation."
            },
            {
                "step": 3,
                "title": "Adverse Weather Synthesis (Client Duplication)",
                "category": "Physical Domain Simulation",
                "summary": "Duplication of training data across 4 simulated edge clients, each experiencing distinct severe weather physics: Clear (baseline daylight), Fog (Koschmieder atmospheric scattering), Rain (directional velocity streaks), and Low-Light (gamma degradation & Poisson noise).",
                "formula": "I_{\\text{fog}}(x) = J(x)e^{-\\beta d(x)} + A(1 - e^{-\\beta d(x)}), \\quad I_{\\text{lowlight}}(x) = (I(x))^\\gamma \\cdot s",
                "input": "Base train images",
                "output": "4 Isolated Client Datasets (Clear, Fog, Rain, Low-Light)",
                "privacy_impact": "Each client holds only its own local environmental weather data."
            },
            {
                "step": 4,
                "title": "Local Client Model Training",
                "category": "Edge Machine Learning",
                "summary": "Each client trains a YOLOv8-nano neural detector locally on its private weather data for E epochs. Minimizes Complete IoU (CIoU) box loss, classification loss, and Distribution Focal Loss (DFL).",
                "formula": "\\mathcal{L}_{\\text{YOLO}} = \\lambda_{\\text{box}} \\mathcal{L}_{\\text{CIoU}} + \\lambda_{\\text{cls}} \\mathcal{L}_{\\text{BCE}} + \\lambda_{\\text{dfl}} \\mathcal{L}_{\\text{DFL}}",
                "input": "Local weather images & initial global weights \\theta_{\\text{global}}^{(t)}",
                "output": "Updated local client weights \\theta_k^{(t+1)}",
                "privacy_impact": "100% privacy: Raw images never leave the client's local node."
            },
            {
                "step": 5,
                "title": "Differential Parameter Upload",
                "category": "Federated Communication",
                "summary": "Clients extract weight state dicts and transmit only parameter tensors (or differential gradients \\Delta \\theta_k = \\theta_k - \\theta_{\\text{global}}) to the central server.",
                "formula": "\\Delta \\theta_k^{(t)} = \\theta_k^{(t)} - \\theta_{\\text{global}}^{(t-1)}",
                "input": "Local model parameters",
                "output": "Cryptographically secure weight updates sent to server",
                "privacy_impact": "Differential Privacy & parameter encryption can be applied."
            },
            {
                "step": 6,
                "title": "Federated Averaging (FedAvg) Central Aggregation",
                "category": "Server Aggregation",
                "summary": "The central server combines model updates across all clients using sample-weighted Federated Averaging. Consolidates weather features without seeing any training images.",
                "formula": "\\theta_{\\text{global}}^{(t)} = \\sum_{k=1}^K \\frac{n_k}{N} \\theta_k^{(t)} = \\sum_{k=1}^4 0.25 \\cdot \\theta_k^{(t)}",
                "input": "Client model updates \\{\\theta_1, \\theta_2, \\theta_3, \\theta_4\\}",
                "output": "Aggregated Global Model \\theta_{\\text{global}}^{(t)}",
                "privacy_impact": "No data leakage; server only inspects mathematical weight matrices."
            },
            {
                "step": 7,
                "title": "Multi-Domain Test Benchmark Evaluation",
                "category": "Validation & Assessment",
                "summary": "The global model and individual client models are evaluated against holdout test benchmarks for Clear, Fog, Rain, Low-Light, and Combined All-Weather conditions.",
                "formula": "\\text{mAP} = \\frac{1}{|C|} \\sum_{c \\in C} \\text{AP}_c, \\quad \\text{Precision} = \\frac{TP}{TP+FP}, \\quad \\text{Recall} = \\frac{TP}{TP+FN}",
                "input": "Trained models & 4:1 test sets",
                "output": "Precision, Recall, mAP@0.5, and mAP@0.5:0.95 metrics",
                "privacy_impact": "Demonstrates federated global model outperforming isolated local models."
            },
            {
                "step": 8,
                "title": "Real-Time Inference & Weather Diagnostics",
                "category": "Deployment & Serving",
                "summary": "When a new image is uploaded, the system performs automatic computer vision weather diagnostics (Dark Channel Prior haze index, luminance lux, rain streak energy) and detects objects using the trained FedDiff model.",
                "formula": "D(x) = \\min_{c} \\left( \\min_{y \\in \\Omega(x)} I^c(y) \\right) \\implies \\text{Fog / Rain / Low-Light / Clear}",
                "input": "User uploaded image",
                "output": "Weather classification badge, bounding boxes, labels, confidence scores",
                "privacy_impact": "Edge-ready deployment for autonomous vehicles, drones, and CCTV."
            }
        ]
    }


@app.get("/api/model-info")
def get_model_info():
    """Returns detailed neural network architecture and federated learning configuration."""
    return {
        "model_name": "FedDiff-YOLOv8n (Federated Diffused Detector)",
        "base_architecture": "Ultralytics YOLOv8 Nano",
        "parameters_count": 3157200,
        "parameters_human": "3.16 Million",
        "gflops": 8.9,
        "layers_count": 129,
        "classes_count": 80,
        "input_resolution": "416x416 or 640x640 adaptive",
        "backbone": {
            "name": "Modified CSPDarknet53",
            "components": ["CBS Conv (Conv2d + BatchNorm2d + SiLU)", "C2f Cross-Stage Partial Bottlenecks", "SPPF (Spatial Pyramid Pooling Fast)"]
        },
        "neck": {
            "name": "PANet (Path Aggregation Network)",
            "components": ["Top-Down Feature Pyramid (FPN)", "Bottom-Up Feature Pyramid", "Multi-Scale Concat Fusion"]
        },
        "head": {
            "name": "Anchor-Free Decoupled Detect Head",
            "components": ["Decoupled Classification Branch (BCE Loss)", "Regression Branch (CIoU + DFL Loss)", "Non-Maximum Suppression (NMS)"]
        },
        "federated_setup": {
            "algorithm": "Federated Averaging (FedAvg)",
            "client_nodes": 4,
            "clients": [
                {"name": "Client 1", "weather": "Clear", "color": "#10b981"},
                {"name": "Client 2", "weather": "Fog", "color": "#06b6d4"},
                {"name": "Client 3", "weather": "Rainy", "color": "#3b82f6"},
                {"name": "Client 4", "weather": "Low-Light", "color": "#f59e0b"}
            ],
            "privacy_guarantees": "Strict zero-raw-data transmission. Clients exchange only PyTorch state_dict tensor parameters."
        }
    }


@app.get("/api/training-history")
def get_training_history():
    """Returns training history across communication rounds."""
    return federated_engine.load_history()


@app.get("/api/benchmark")
def get_benchmark():
    """Returns comparative metrics across models and weather conditions."""
    benchmark_path = "models/benchmark_comparison.json"
    if os.path.exists(benchmark_path):
        with open(benchmark_path, "r") as f:
            return json.load(f)
    else:
        # Generate baseline benchmark comparison
        return federated_engine.update_benchmark_comparison()


def async_run_round(round_num: int):
    """Background task to execute a federated round with live progress reporting."""
    global training_state
    training_state["is_training"] = True
    training_state["current_round"] = round_num
    training_state["current_step"] = "Initializing"
    training_state["status_message"] = f"Round {round_num}: Initializing decentralized nodes..."
    training_state["progress_percent"] = 5
    timestamp = time.strftime('%H:%M:%S')
    training_state["logs"].append(f"[{timestamp}] Communication Round {round_num} launched.")

    def on_progress(pct, step, log):
        ts = time.strftime('%H:%M:%S')
        training_state["progress_percent"] = pct
        training_state["current_step"] = step
        training_state["status_message"] = log
        training_state["logs"].append(f"[{ts}] ({step}) {log}")
        if len(training_state["logs"]) > 40:
            training_state["logs"] = training_state["logs"][-40:]

    try:
        federated_engine.run_federated_round(round_num=round_num, epochs_per_client=1, progress_callback=on_progress)
        training_state["status_message"] = f"Round {round_num} completed successfully!"
        training_state["progress_percent"] = 100
        training_state["current_step"] = "Finished"
        ts = time.strftime('%H:%M:%S')
        training_state["logs"].append(f"[{ts}] Round {round_num} finished. Global model synchronized and persisted.")
    except Exception as e:
        training_state["status_message"] = f"Error during round {round_num}: {str(e)}"
        training_state["current_step"] = "Error"
        ts = time.strftime('%H:%M:%S')
        training_state["logs"].append(f"[{ts}] ERROR: {str(e)}")
    finally:
        training_state["is_training"] = False


@app.post("/api/run-round")
def trigger_round(background_tasks: BackgroundTasks):
    """Triggers execution of the next federated communication round."""
    if training_state["is_training"]:
        raise HTTPException(status_code=400, detail="A federated training round is already in progress.")

    history = federated_engine.load_history()
    next_round = history.get("latest_round", 0) + 1

    background_tasks.add_task(async_run_round, next_round)
    return {
        "status": "started",
        "round": next_round,
        "message": f"Federated Communication Round {next_round} launched in background."
    }


@app.get("/api/samples")
def get_samples():
    """Returns curated adverse weather sample images."""
    samples = [
        {
            "id": "fog_sample",
            "name": "Foggy Highway",
            "weather": "Fog",
            "description": "Koschmieder atmospheric scattering with high haze veil and reduced contrast.",
            "url": "/samples/fog_sample.jpg"
        },
        {
            "id": "rain_sample",
            "name": "Heavy Rain Street",
            "weather": "Rainy",
            "description": "Directional rain velocity streaks with atmospheric misting and droplet noise.",
            "url": "/samples/rain_sample.jpg"
        },
        {
            "id": "lowlight_sample",
            "name": "Low-Light Night Urban",
            "weather": "Low-Light",
            "description": "Severe illumination loss, gamma degradation, and sensor noise.",
            "url": "/samples/lowlight_sample.jpg"
        },
        {
            "id": "clear_sample",
            "name": "Clear Daylight Street",
            "weather": "Clear",
            "description": "Standard daylight conditions with sharp edges and optimal illumination.",
            "url": "/samples/clear_sample.jpg"
        }
    ]
    return samples


@app.post("/api/detect")
async def run_detection(
    file: UploadFile = None,
    sample_id: str = Form(None),
    model_key: str = Form("feddiff_global"),
    confidence: float = Form(0.25)
):
    """
    Accepts an uploaded image or sample ID, runs weather diagnosis, and performs object detection.
    """
    img_bgr = None

    if file and file.filename:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    elif sample_id:
        sample_path = os.path.join("samples", f"{sample_id}.jpg")
        if not os.path.exists(sample_path):
            sample_path = os.path.join("samples", f"{sample_id}")
        if os.path.exists(sample_path):
            img_bgr = cv2.imread(sample_path)

    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image input or sample ID.")

    result = inference_engine.detect(img_bgr, model_key=model_key, conf_thresh=confidence)
    return result


@app.post("/api/compare")
async def compare_models(
    file: UploadFile = None,
    sample_id: str = Form(None),
    local_model_key: str = Form("client_clear"),
    confidence: float = Form(0.25)
):
    """
    Runs both FedDiff Global Model and a Local Model on the image to show the federated improvement.
    """
    img_bgr = None

    if file and file.filename:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    elif sample_id:
        sample_path = os.path.join("samples", f"{sample_id}.jpg")
        if not os.path.exists(sample_path):
            sample_path = os.path.join("samples", f"{sample_id}")
        if os.path.exists(sample_path):
            img_bgr = cv2.imread(sample_path)

    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image input or sample ID.")

    weather_info = analyze_weather(img_bgr)
    global_res = inference_engine.detect(img_bgr, model_key="feddiff_global", conf_thresh=confidence)
    local_res = inference_engine.detect(img_bgr, model_key=local_model_key, conf_thresh=confidence)

    return {
        "weather_analysis": weather_info,
        "global_model": {
            "model_name": "FedDiff Global Model (Federated)",
            "detections": global_res["detections"],
            "detection_count": global_res["detection_count"],
            "rendered_image": global_res["rendered_image"]
        },
        "local_model": {
            "model_name": f"Local Model ({local_model_key.replace('_', ' ').title()})",
            "detections": local_res["detections"],
            "detection_count": local_res["detection_count"],
            "rendered_image": local_res["rendered_image"]
        },
        "analysis_verdict": f"The FedDiff Global Model detected {global_res['detection_count']} object(s) with weather-invariant feature fusion, whereas the single-domain local model detected {local_res['detection_count']} object(s)."
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
