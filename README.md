# Monocular Depth Estimation

A full-stack monocular depth estimation project featuring a **FastAPI + PyTorch** inference backend, a **Depth Anything** (`ViT-S` / `DINOv2`) local model, an interactive web UI with **3D mesh visualization**, and modular **U-Net / DPT** depth architectures for experimentation.

---

## Features

### Web Application (`app.py` & `frontend/index.html`)
- **Local SOTA Inference**: Loads the pretrained `DepthAnythingForDepthEstimation` model from `./trained_depth_model` using Hugging Face `transformers`, with automatic device selection (`CUDA` → Apple `MPS` → `CPU`).
- **Automatic Fallbacks**: Falls back to `MiDaS_small` (`torch.hub`) or a lightweight `ResNet-18` depth proxy if the local model is unavailable.
- **Interactive Frontend**:
  - **Drag-and-drop image upload** (`PNG`, `JPG`, `JPEG`, `WEBP`) plus 3 built-in synthetic test presets (**Living Room**, **Mountain**, **Portrait**).
  - **9 Depth Colormaps**: `magma`, `turbo`, `plasma`, `inferno`, `viridis`, `cividis`, `twilight`, `ocean`, and `gray`.
  - **Depth Inversion Toggle**: Switch between `Close = Bright` and `Close = Dark`.
  - **3 Inspection Modes**:
    1. **3-Panel Inspection**: Original RGB, colorized depth map, and Sobel depth edge map (with one-click PNG downloads).
    2. **Split Comparison**: Interactive before/after slider overlaying RGB and depth.
    3. **Interactive 3D Mesh**: Real-time Three.js (`OrbitControls`) 3D surface displaced from the predicted depth grid.
  - **Live Telemetry**: Displays active model, compute device, inference latency (ms), resolution, and min/mean/max depth stats.

### Modular Architectures & Utilities (`model.py`, `utils.py`, `config/default.yaml`)
- **`UNetDepth`**: Pretrained ResNet (`resnet18`, `resnet34`, `resnet50`, `resnet101`) encoder with bilinear upsampling skip-connection decoder blocks (avoiding `ConvTranspose2d` checkerboard artifacts) and a configurable `DepthHead`.
- **`DPTDepth`**: Dense Prediction Transformer-style hybrid decoder using 1×1 reassemble projections, `ResidualConvUnit` (RCU), and multi-scale `FeatureFusionBlock`s.
- **`DepthHead` Activations**: Supports `sigmoid_scaled`, `softplus`, `exp` / `log_depth`, and `linear`.
- **Training & Evaluation Config (`config/default.yaml`)**: Hyperparameters tuned for NYU Depth v2 (`320×256`, `0.001m–10.0m`), layer-wise learning rates (`encoder_lr: 1e-4`, `decoder_lr: 1e-3`), `AdamW`, `OneCycleLR`, AMP, early stopping, and standard depth metrics (`abs_rel`, `sq_rel`, `rmse`, `rmse_log`, `delta_1`, `delta_2`, `delta_3`).
- **Utilities (`utils.py`)**: YAML config loader, deterministic seed setup, depth colorization, 4-panel batch visualization (`visualize_batch`), checkpoint save/load helpers, `AverageMeter`, and tensor sanity checks.

---

## Project Structure

```text
Computer_vision/
├── app.py                        # FastAPI backend serving API endpoints and frontend
├── frontend/
│   └── index.html                # Single-page UI with 3-panel view, slider & Three.js 3D mesh
├── trained_depth_model/          # Local Depth Anything weights & processor config
│   ├── config.json
│   ├── model.safetensors
│   └── preprocessor_config.json
├── model.py                      # UNetDepth, DPTDepth, DepthHead, build_model & diagnostics
├── utils.py                      # Config, seeding, colorization, checkpoints & visualization
├── config/
│   └── default.yaml              # Training, dataset, loss & evaluation configuration
└── requirements.txt              # Python dependencies
```

---

## Getting Started

### 1. Install Dependencies

Install the core dependencies from `requirements.txt`, along with the web server and Transformers packages used by `app.py`:

```bash
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart transformers safetensors
```

### 2. Run the Web Application (Backend + Frontend)

```bash
python3 app.py
```

The FastAPI server starts on **`http://0.0.0.0:8000`** and serves both the API and the frontend UI. Open **[http://localhost:8000](http://localhost:8000)** in your browser.

### 3. Run Model Architecture Diagnostics (Optional)

Verify `UNetDepth` and `DPTDepth` output shapes, activation bounds, end-to-end gradient flow, and CPU inference latency:

```bash
python3 model.py
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the frontend web interface (`frontend/index.html`) |
| `GET` | `/health` | Returns model readiness, loaded model name/kind, and active device (`cuda`, `mps`, or `cpu`) |
| `POST` | `/predict` | Accepts multipart form data (`file`, `colormap`, `invert_depth`) and returns base64 PNGs (`original`, `colorized_depth`, `edge_map`, `raw_depth_grayscale`), `depth_stats`, and `depth_grid_preview` |
| `GET` | `/static/*` | Serves static assets from `frontend/` |
