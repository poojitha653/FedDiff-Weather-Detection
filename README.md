# FedDiff - Privacy-Preserving Object Detection Across Adverse Weather

**FedDiff** is a federated learning-based object detection system designed to maintain high detection accuracy across severe adverse weather conditions—including **Dense Fog**, **Heavy Rain**, **Low-Light / Night**, and **Clear Daylight**—without centralizing or sharing edge clients' private image data.

Developed as a native web application and research project, FedDiff implements decentralized Federated Averaging (**FedAvg**) on top of an anchor-free **YOLOv8-nano** neural detector, demonstrating how multi-domain edge collaboration solves catastrophic weather degradation in computer vision.

---

## 🌟 Key Highlights & Innovations

1. **Decentralized Privacy-Preserving Architecture**:
   - Zero raw images are ever transferred to the central server.
   - Clients compute local gradient updates on private environmental images and exchange only PyTorch `state_dict` parameter tensors.
   - Bandwidth savings: Transfers compact floating-point parameter state dicts instead of hundreds of megabytes of raw image data.

2. **Physically Grounded Adverse Weather Simulation**:
   - **Fog (Client 2)**: Koschmieder Atmospheric Scattering Model $I(x) = J(x)e^{-\beta d(x)} + A(1 - e^{-\beta d(x)})$ with depth gradient estimation and atmospheric veil illumination.
   - **Rain (Client 3)**: Directional rain streak synthesis using tilted convolution kernels, motion blur, and rain mist scattering.
   - **Low-Light (Client 4)**: Non-linear gamma degradation $I_{\text{dark}} = I^\gamma \cdot s$, Purkinje scotopic tone shifting, and high-ISO sensor shot noise.
   - **Clear (Client 1)**: Daylight daylight baseline.

3. **Stratified 4:1 Train/Test Partitioning**:
   - Pascal VOC 2007 dataset (5,011 images, 20 object classes) parsed and mapped to normalized YOLO coordinates.
   - Stratified per-class split preserving the exact 4:1 ratio (80% training, 20% holdout testing).

4. **Multi-Domain Holdout Test Benchmarks**:
   - Holdout test sets for Clear, Fog, Rain, Low-Light, and Combined All-Weather.
   - Evaluates real metrics: **Precision**, **Recall**, **mAP@0.5**, and **mAP@0.5:0.95**.

5. **Automated Computer Vision Weather Diagnostics**:
   - When an image is uploaded, the system extracts Dark Channel Prior (DCP) haze index, luminance lux, rain streak high-frequency energy, and contrast deviation to classify weather condition with confidence percentages.

6. **Interactive Side-by-Side Comparison Mode**:
   - Visually compare the **FedDiff Global Model** against single-weather Local Models (e.g. Clear-Only) to demonstrate the federated learning advantage in adverse conditions.

---

## 📐 Mathematical Framework

### 1. Federated Averaging (FedAvg)
At communication round $t$, the central server aggregates client weights:
$$\theta_{\text{global}}^{(t+1)} = \sum_{k=1}^K \frac{n_k}{N} \theta_k^{(t)}$$
Where $K = 4$ clients, $n_k$ is the local sample count, and $N = \sum n_k$.

### 2. Parameter Divergence Tracking
Measures how much client weights specialize into local weather distributions:
$$\text{Divergence}_k = \|\theta_k^{(t)} - \theta_{\text{global}}^{(t-1)}\|_2$$

### 3. YOLO Objective Function
$$\mathcal{L}_{\text{YOLO}} = \lambda_{\text{box}} \mathcal{L}_{\text{CIoU}} + \lambda_{\text{cls}} \mathcal{L}_{\text{BCE}} + \lambda_{\text{dfl}} \mathcal{L}_{\text{DFL}}$$
Complete IoU ($\mathcal{L}_{\text{CIoU}}$) ensures geometric boundary alignment even when atmospheric haze obscures object edges.

---

## 🚀 Running the Web Application

### Prerequisites
- Python 3.10+
- PyTorch 2.x
- Ultralytics YOLO
- FastAPI & Uvicorn
- OpenCV & NumPy

### Quick Start
To launch the native web application:
```powershell
python app.py
```
Open your browser and navigate to:
```
http://localhost:8000
```

---

## 🖥️ Web Application Features

- **Detection Lab**:
  - Drag-and-drop or file upload for any image from your computer.
  - Quick-preset test scenarios: *Fog Highway*, *Heavy Rain*, *Low-Light*, and *Clear Daylight*.
  - Live automated weather classification badge and diagnostic telemetry bars.
  - Interactive confidence threshold slider (0.10 – 0.90).
  - Side-by-side split comparison mode (Global Model vs Single-Domain Local Model).
  - High-tech bounding box rendering with glow effects, confidence badges, and object inventory.

- **Federated Training Studio**:
  - Interactive decentralized network topology diagram with glowing server hub and 4 client nodes.
  - Live parameter divergence tracking per client.
  - Communication rounds convergence chart (mAP@0.5 vs Rounds).
  - One-click "Run Next Federated Round" button with real-time execution.

- **Complete Pipeline Explorer**:
  - Step-by-step interactive diagram of the entire 8-stage ML and FL lifecycle.
  - Detailed mathematical formulations, inputs, outputs, and privacy impact.

- **Benchmarks & Metrics**:
  - Multi-weather evaluation matrix (Precision, Recall, mAP@0.5, mAP@0.5:0.95).
  - Multi-weather robustness Radar Chart.
  - Comparative Bar Chart.

- **Model & Architecture Blueprint**:
  - Detailed breakdown of YOLOv8n (CSPDarknet backbone, PANet neck, Decoupled Detect head).
  - Privacy compliance guarantees for student and academic presentations.

---

## 📂 Project Structure

```
Antigravity-FedDiff/
├── app.py                     # FastAPI REST API & Web Server
├── feddiff_core/
│   ├── dataset_prep.py        # VOC XML parser, 4:1 split, client duplication
│   ├── weather_transform.py   # Koschmieder fog, rain streaks, low-light gamma
│   ├── weather_detector.py    # Dark Channel Prior haze, lux, rain energy detector
│   ├── federated_engine.py    # FedAvg orchestrator, training rounds, evaluation
│   └── inference.py           # Single & comparison YOLO inference engine
├── static/
│   ├── index.html             # Sleek glassmorphic web dashboard
│   ├── style.css              # Custom cyber-dark theme & animations
│   └── app.js                 # Frontend interactive controller & Chart.js charts
├── models/
│   ├── global_model_feddiff.pt # Trained Federated Global Model
│   ├── clear_model.pt         # Client 1 local model
│   ├── fog_model.pt           # Client 2 local model
│   ├── rain_model.pt          # Client 3 local model
│   ├── lowlight_model.pt      # Client 4 local model
│   ├── training_history.json  # Communication rounds history & loss curves
│   └── benchmark_comparison.json # Multi-weather benchmark matrix
├── samples/                   # Curated adverse weather preset images
└── data/                      # Pascal VOC 2007 dataset & partitioned clients
```

---

## 🎓 Student Project Summary

- **Problem Addressed**: Standard object detectors trained on clear weather degrade significantly under adverse weather conditions (fog, rain, low light), yet centralizing sensitive data across autonomous vehicles or surveillance cameras causes severe privacy violations.
- **Solution Developed**: FedDiff partitions data across 4 simulated edge clients representing isolated weather domains. Using Federated Averaging (`FedAvg`), clients exchange only model parameter updates, training a unified global detector that achieves high detection accuracy across all weather conditions while keeping raw images 100% private.
