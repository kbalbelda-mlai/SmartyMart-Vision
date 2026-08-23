<p align="center">
  <img src="docs/images/smartmartvision-banner.png" alt="SmartyMart-Vision banner" width="100%">
</p>

# SmartyMart-Vision

### Streamlined Data Pipeline in Object Detection for Common Grocery POS

**SmartyMart-Vision** is a local, camera-assisted grocery point-of-sale prototype that connects **computer vision, synthetic data generation, model training, inventory management, checkout, and sales analytics** in one application.

The project is designed around a practical object-detection problem: collecting and manually annotating large image datasets for every grocery item can quickly become expensive and difficult to maintain. Instead, SmartyMart-Vision uses a small set of transparent product references and reusable background pools to automatically construct YOLO-format training scenes, train a **YOLOv8n** detector, and deploy the resulting model to a browser-based customer scanner.

---

## Preview

<p align="center">
  <img src="docs/images/landing_page.png" alt="SmartyMart-Vision admin analytics dashboard" width="90%">
  <br>
  <sub><b>Customer and admin entry point</b></sub>
</p>

<p align="center">
  <img src="docs/images/customer_scanner.png" alt="SmartyMart-Vision admin analytics dashboard" width="90%">
  <br>
  <sub><b>Webcam-assisted grocery detection and checkout</b></sub>
</p>

<p align="center">
  <img src="docs/images/analytics_dashboard.png" alt="SmartyMart-Vision admin analytics dashboard" width="90%">
  <br>
  <sub><b>Admin dashboard for transaction and sales monitoring</b></sub>
</p>

---

## What SmartyMart-Vision Does

SmartyMart-Vision connects the full object-detection workflow to a usable grocery POS interface.

* **Manages grocery items and prices** through an authenticated admin interface.
* **Stores three transparent PNG references per item** for use in synthetic-data generation.
* **Generates labeled synthetic training scenes** across solid-color, patterned, and real-life backgrounds.
* **Creates YOLO annotations automatically** from the known placement of each composited product.
* **Trains and validates YOLOv8n** using a standard model-update workflow with memory-aware batch fallback.
* **Uses the trained detector in a browser webcam scanner** for live grocery recognition.
* **Matches detections back to active inventory records** before accepting an item into the POS cart.
* **Uses stable-detection timing and configurable thresholds** to reduce accidental cart additions.
* **Records completed transactions** in SQLite and retains item-price snapshots for transaction history.
* **Provides admin analytics** for transaction counts, items sold, and sales over selectable date ranges.
* **Separates customer and administrative workflows** with authenticated user and owner controls.

---

## How It Works

```mermaid
flowchart LR
    A[Admin Item Catalog] --> B[(SQLite Inventory)]
    A --> C[3 Transparent PNG References per Item]
    D[Background Pools] --> E[Synthetic Scene Generator]
    C --> E
    B --> E
    E --> F[Automatic YOLO Labels]
    F --> G[70 / 20 / 10 Dataset Split]
    G --> H[YOLOv8n Training & Validation]
    H --> I[Active best.pt Model]

    J[Browser Webcam] --> K[Canvas JPEG Frames]
    K --> L[FastAPI Inference]
    I --> L
    B --> L
    L --> M[Threshold + Stable Detection]
    M --> N[POS Cart & Checkout]
    N --> O[(Transactions)]
    O --> P[Admin Analytics]
```

### 1. Item references and inventory

Each active grocery item is stored in the application database together with its name, price, status, and **exactly three PNG reference images**.

Reference files are saved using a predictable structure such as:

```text
data/item_refs/
└── ITEM000001/
    ├── ref_01.png
    ├── ref_02.png
    └── ref_03.png
```

The synthetic pipeline validates that each reference is a PNG with transparency before it is used for training. Replacing an item's reference images also marks the model for retraining so the detector and current catalog remain aligned.

### 2. Synthetic dataset generation

Rather than requiring hundreds of manually photographed and annotated images for every product, the generator creates training scenes programmatically.

By default, each active item is guaranteed as the principal object in **300 synthetic scenes at 640 × 640 pixels**. Product references are randomly transformed through scaling, placement, horizontal flipping, approximately **±25° rotation**, optional shadows, brightness and contrast variation, and image noise.

Scenes are sampled across:

* **Solo-item scenes** — 40%
* **2–3 copies of the same item** — 20%
* **4–5 copies of the same item** — 20%
* **Mixed-item scenes** — 20%

Backgrounds are sampled from three user-provided pools:

```text
data/backgrounds/
├── solid_colors/    # 30%
├── patterns/        # 25%
└── real_life/       # 45%
```

Because the compositor knows each object's exact location, normalized **YOLO bounding-box annotations are produced automatically**. Generated samples are then assigned to **70% training, 20% validation, and 10% test** splits.

### 3. YOLO training and model update

The generated dataset is used to fine-tune a pretrained **Ultralytics YOLOv8n** detector.

The standard configuration uses:

* **640 px** training images
* Up to **300 epochs**
* **50-epoch early-stopping patience**
* Validation during training
* Automatic `best.pt` and `last.pt` model artifacts
* CUDA, Apple MPS, or CPU training-device detection
* Power-of-two batch-size fallback when a GPU or device runs out of memory


### 4. Live scanner and checkout

The customer scanner uses the browser's `getUserMedia` camera API. Video frames are copied to a hidden HTML canvas, encoded as JPEG images, and sent to the FastAPI backend for inference.

The backend loads the active YOLO model and runs customer inference on **CPU** for a lightweight, stable deployment path. Predictions are matched against active inventory items, filtered using configurable confidence and IoU thresholds, and exposed to the frontend with bounding boxes and item information.

A short stable-detection window prevents a single transient prediction from immediately entering the cart. Customers can then review detected items, undo or clear the cart, and complete checkout.

### 5. Transactions and analytics

Successful checkouts are persisted in SQLite with transaction-level and line-item records. The admin dashboard reads these records to summarize selected-date sales, items sold, transaction counts, and sales trends.

This closes the loop from **catalog preparation → synthetic data → model training → live detection → POS transaction → operational analytics**.

---

## Synthetic Data & Model Output

The repository includes selected documentation figures from the training workflow. The full generated dataset and model workspace are intentionally treated as runtime artifacts rather than committed source files.

<table>
  <tr>
    <td width="42%" align="center">
      <img src="docs/images/synthetic_samples.png" alt="SmartyMart-Vision synthetic object-detection samples" width="100%">
      <br>
      <sub><b>Example synthetic scenes with generated bounding boxes</b></sub>
    </td>
    <td width="58%" align="center">
      <img src="docs/images/confusion_matrix.png" alt="SmartyMart-Vision YOLO confusion matrix" width="100%">
      <br>
      <sub><b>Confusion matrix from a saved training run</b></sub>
    </td>
  </tr>
</table>

The synthetic examples demonstrate the intended variation in backgrounds, product orientation, scene composition, and object count. The confusion matrix is included as a representative model-evaluation artifact; exact performance will vary when the catalog, reference images, backgrounds, or training configuration are changed.

---

## Technical Stack

| Area                          | Technologies                                                                                     |
| ----------------------------- | ------------------------------------------------------------------------------------------------ |
| **Computer Vision**           | Ultralytics YOLOv8n, PyTorch                                                                     |
| **Synthetic Data Generation** | Pillow, NumPy, automatic YOLO bounding-box labeling                                              |
| **Model Training**            | YOLO training / validation, CUDA / Apple MPS / CPU device selection, memory-aware batch fallback |
| **Backend / API**             | Python, FastAPI, Uvicorn, Pydantic                                                               |
| **Database / ORM**            | SQLite, SQLAlchemy, SQL                                                                          |
| **Frontend**                  | React 18, React Router, JavaScript / JSX, Vite 5, HTML5, CSS3                                    |
| **Browser Vision Input**      | MediaDevices `getUserMedia`, HTML Canvas, JPEG frame capture                                     |
| **Authentication**            | PBKDF2-HMAC-SHA256 password hashing, signed bearer-style session tokens                          |
| **Testing / Validation**      | pytest, HTTPX, project validation scripts                                                        |
| **Runtime Monitoring**        | psutil, training progress and model-status logging                                               |

### Covered Topics

`Computer Vision` · `Object Detection` · `YOLOv8` · `Synthetic Data Generation` · `Automatic Annotation` · `Data Augmentation` ·  `FastAPI` · `React` · `REST APIs` · `SQLite` · `SQLAlchemy` · `Authentication` · `Point of Sale` · `Inventory Management` · `Transaction Analytics` · `Full-Stack ML Application`

---

## Local Installation

### Requirements

Before running SmartyMart-Vision locally, install:

* **Python 3.10+**
* **Node.js 18+** and npm
* A modern browser with webcam access for the customer scanner
* The packages listed in `requirements.txt`
* A **CUDA-capable GPU** or Apple Silicon / MPS environment is recommended for practical model retraining; CPU training is supported but substantially slower

The publishing package intentionally excludes the large project dataset, generated synthetic images, trained weights, and training workspaces. These must be supplied or regenerated when retraining the detector.

### 1. Clone the repository

```bash
git clone <YOUR-REPOSITORY-URL>
cd SmartyMart-Vision
```

### 2. Create a Python environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the environment

Copy the supplied example:

**macOS / Linux**

```bash
cp .env.example .env
```

**Windows PowerShell**

```powershell
copy .env.example .env
```

The example contains the main runtime settings:

```env
SMARTYMART_DATABASE_URL=sqlite:///./database/smartymart.db
SMARTYMART_DEFAULT_ADMIN_USERNAME=Admin
SMARTYMART_DEFAULT_ADMIN_PASSWORD=ChangeMe123!
SMARTYMART_SECRET_KEY=change-this-secret
VITE_API_BASE=http://localhost:8000
```

Change the default password and secret before using the application beyond local testing.

### 5. Initialize the database

```bash
python scripts/init_db.py
```

### 6. Install and build the frontend

```bash
cd frontend
npm install
npm run build
cd ..
```

### 7. Start the application

```bash
python backend/run_backend.py
```

Open:

```text
http://127.0.0.1:8000
```

The FastAPI backend serves the built React application from the same origin.

---

## Preparing Data for Model Training

To train or update the detector, create the required item-reference and background assets.

Each active item must have three transparent PNG references. These are normally uploaded through the admin item-management interface and stored automatically under:

```text
data/item_refs/ITEM000001/
```

Populate all three background pools before synthetic generation:

```text
data/backgrounds/
├── solid_colors/
├── patterns/
└── real_life/
```

Automatic fallback backgrounds are disabled by default so the training workflow uses the intended user-provided assets.

Once the catalog and backgrounds are ready, use the application's **Update Model** workflow to generate the synthetic dataset, train and validate YOLOv8n, and promote the resulting model for scanner inference.


## License

This project is released under the **MIT License**. See [`LICENSE`](LICENSE) for details.

---

## Technology & Project Badges

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python\&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi\&logoColor=white)
![React](https://img.shields.io/badge/React-18.3-61DAFB?logo=react\&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-5.4-646CFF?logo=vite\&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68)
![PyTorch](https://img.shields.io/badge/PyTorch-Model%20Training-EE4C2C?logo=pytorch\&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite\&logoColor=white)
![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-2.0-D71F00)
![Pillow](https://img.shields.io/badge/Pillow-Image%20Synthesis-4B8BBE)
![NumPy](https://img.shields.io/badge/NumPy-Data%20Processing-013243?logo=numpy\&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-Object%20Detection-5C6BC0)
![Synthetic Data](https://img.shields.io/badge/Data-Synthetic%20Generation-8A2BE2)
![Webcam](https://img.shields.io/badge/Inference-Webcam%20Scanner-2E8B57)
![pytest](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest\&logoColor=white)

</p>
