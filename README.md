# Radivexa AI
### Explainable Diagnostic Imaging and Clinical Decision Support System for X-Ray & MRI

**Analyze scans · Explain predictions · Support imaging research**

![Python](https://img.shields.io/badge/Python-3.11-3776AB) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688) ![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C) ![Grad-CAM](https://img.shields.io/badge/Explainability-Grad--CAM-783c56) ![SQLite](https://img.shields.io/badge/Database-SQLite-003B57) ![HTML](https://img.shields.io/badge/Frontend-HTML%20CSS%20JS-E34F26)

[Overview](#01--project-overview) · [Features](#02--core-features) · [Screenshots](#03--application-screenshots) · [Setup](#07--getting-started) · [Models](#10--models-and-datasets) · [Explainability](#11--explainability-with-grad-cam)

> **Prototype notice:** Radivexa AI is an educational research prototype, not a clinically validated diagnostic device. Model scores and attention maps must not be used to make medical decisions.

## 01 · Project overview

Radivexa AI is a local deep learning application for brain MRI and chest X-ray analysis. It combines image classification, Grad-CAM visual explanations, structured model outputs and scan history in a responsive web dashboard. It is designed to demonstrate explainable medical imaging workflows without paid cloud services.

## 02 · Core features

| Feature | Description |
|---|---|
| Brain MRI | Four-class image classification |
| Chest X-ray | Six-label disease score prediction |
| Image upload | PNG, JPEG, JFIF, BMP, WebP, TIFF and supported single-frame grayscale DICOM, subject to decoder support |
| Explainable AI | Grad-CAM attention overlays |
| Dashboard | Responsive HTML, CSS and JavaScript interface |
| Scan history | SQLite-backed records with refresh and deletion controls |
| Model evaluation | Classification reports and confusion matrices; disease-wise X-ray AUROC |
| Local execution | FastAPI and PyTorch on CPU; no paid cloud required |

## 03 · Application screenshots

Add screenshots of your running application to `docs/images/` and uncomment the corresponding image references.

### 3.1 Overview dashboard
<img width="959" height="409" alt="image" src="https://github.com/user-attachments/assets/00533f73-a9db-4fae-86ea-ac0403e7c3d8" />

### 3.2 Scan analysis and model scores
<img width="959" height="413" alt="image" src="https://github.com/user-attachments/assets/80db1eae-c6ac-4ea1-86e3-eeb752c4d42f" />

### 3.3 Grad-CAM visualization
<img width="958" height="344" alt="image" src="https://github.com/user-attachments/assets/d93c1a56-7483-45f7-9f01-35236a6b02a3" />

###3.4 Model performance
<img width="938" height="399" alt="image" src="https://github.com/user-attachments/assets/d5df9d9b-0dbb-4e30-af85-524d0fc1563e" />


### 3.5 Scan history
<img width="949" height="391" alt="image" src="https://github.com/user-attachments/assets/0ef358ed-dec0-4ad6-afee-b284ff40d830" />

### 3.6 About
<img width="941" height="395" alt="image" src="https://github.com/user-attachments/assets/a631eb07-bdc1-45f8-a2b8-28f52e1e10e2" />



## 04 · Technology stack

| Layer | Technology |
|---|---|
| Programming | Python |
| Backend | FastAPI, Uvicorn |
| Deep learning | PyTorch, Torchvision |
| Image processing | Pillow, NumPy, pydicom |
| Explainability | Grad-CAM |
| Evaluation | scikit-learn |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| Development | VS Code, Git, GitHub |

## 05 · System architecture

```mermaid
flowchart TD
    A[Web dashboard] --> B[FastAPI]
    B --> C[Image decoding and preprocessing]
    C --> D{Selected modality}
    D --> E[MRI classifier]
    D --> F[X-ray classifier]
    E --> G[Model scores and Grad-CAM]
    F --> G
    G --> H[Structured research output]
    H --> A
    B --> I[(SQLite scan history)]
    I --> B
```

## 06 · Project structure

```text
Radivexa-AI/
├── app.py                 # FastAPI application
├── engine.py              # Image decoding, inference and Grad-CAM
├── index.html             # Web dashboard
├── train.py               # Model training
├── evaluate.py            # Model evaluation
├── prepare_dataset.py     # MRI dataset preparation
├── prepare_xray.py        # X-ray dataset preparation
├── requirements.txt
├── .gitignore
├── README.md
├── datasets/              # Local datasets (not committed)
├── models/                # Local model checkpoints (not committed)
└── history.db             # Local database (not committed)
```

## 07 · Getting started

### Prerequisites

Python 3.11, Git, VS Code and sufficient local disk space for datasets and model weights.

### Windows PowerShell setup

```powershell
git clone https://github.com/YOUR_USERNAME/Radivexa-AI.git
cd Radivexa-AI
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Replace `YOUR_USERNAME` with the repository owner's GitHub username.

## 08 · Running the application

Prepare datasets and train compatible model checkpoints before performing inference.

```powershell
python -m uvicorn app:app --reload
```

Open http://127.0.0.1:8000 in your browser. Do not open `index.html` directly or use Live Server for API requests.

## 09 · Application workflow

1. Select brain MRI or chest X-ray.
2. Upload a de-identified image of the selected modality.
3. Submit the scan for analysis.
4. The backend decodes and preprocesses the image.
5. The selected model generates scores and a Grad-CAM overlay.
6. Review the research output and manage scan history.

## 10 · Models and datasets

| Modality | Baseline architecture | Upgrade architecture | Output |
|---|---|---|---|
| MRI | VGG16 | MobileNetV3 Large | Softmax, four classes |
| X-ray | ResNet50 | ResNet18 | Sigmoid, six labels |

MRI classes: Glioma, Meningioma, Pituitary tumor and No tumor.

X-ray labels: Atelectasis, Cardiomegaly, Edema, Effusion, Pneumonia and Pneumothorax.

The MRI dataset used in development was a Kaggle brain tumor MRI dataset (approximately 5,600 training and 1,600 testing images). The X-ray data came from the NIH ChestX-ray sample dataset. Obtain the original datasets under their applicable terms; they are not distributed with this repository.

Place MRI data in `datasets/mri/Training/` and `datasets/mri/Testing/`, with class folders `glioma`, `meningioma`, `pituitary`, `notumor`. Place X-ray images and `sample_labels.csv` under `datasets/xray/`.

```powershell
python prepare_dataset.py
python prepare_xray.py
python train.py mri train_mri.csv --epochs 5 --batch-size 8
python train.py xray train_xray.csv --epochs 5 --batch-size 8
```

The training commands target the upgraded training implementation. ImageNet pretrained weights may require an initial internet download. Old baseline checkpoints are incompatible with upgraded architectures; retain backups and retrain before switching models.

## 11 · Explainability with Grad-CAM

Gradient-weighted Class Activation Mapping uses gradients of a selected model output with respect to convolutional feature maps to generate a spatial attention overlay. Highlighted areas indicate regions influencing the selected model score, not confirmed disease locations or segmentation masks.

## 12 · API documentation

Interactive API documentation: http://127.0.0.1:8000/docs

| Method | Route | Dashboard purpose |
|---|---|---|
| GET | `/` | Dashboard |
| POST | `/analyze` | Upload file and modality using multipart form data |
| GET | `/history` | Retrieve records |
| DELETE | `/history/{id}` | Delete a record |
| DELETE | `/history` | Clear records |

These routes reflect the dashboard's expected API contract; verify against the running backend's OpenAPI documentation.

## 13 · Testing and evaluation

### Measured baseline results

Initial models were trained on 400 images per modality for one epoch.

| Metric | Baseline | Upgraded model |
|---|---:|---|
| MRI accuracy | 33.94% | Not verified |
| MRI macro F1 | 0.24 | Not verified |
| X-ray exact match | 67.57% | Not verified |
| X-ray macro F1 | 0.02 | Not verified |
| X-ray micro recall | 0.04 | Not verified |

MRI evaluation used 1,600 images and X-ray evaluation used 1,144 images. X-ray exact match alone is misleading because of class imbalance. The measured baseline is inadequate for clinical use. Improved model performance and inference latency have not been verified.

Run `python evaluate.py --help` to inspect the evaluation script's available arguments. Verify upload, inference, heatmap rendering, history refresh and deletion against the running application.

## 14 · Security and privacy

- Use de-identified research images only.
- Keep datasets, model weights, databases, credentials and virtual environments out of Git.
- Run locally; the prototype is not designed for public clinical deployment.
- No claim of regulatory compliance or clinical data security certification is made.

## 15 · Limitations

- Baseline accuracy and disease recall are insufficient for clinical use.
- Model scores are not calibrated clinical probabilities.
- MRI patient-level independence cannot be established from the available folder labels.
- DICOM support is limited to supported single-frame grayscale images.
- CPU inference speed depends on hardware and model loading behavior.
- No external clinical validation has been performed.

## 16 · Future enhancements

- Evaluate upgraded models and optimize disease-specific thresholds.
- Improve class imbalance handling and patient-level validation.
- Cache models safely and benchmark inference latency.
- Add automated tests and dynamic evaluation metrics.
- Expand imaging format support and investigate external validation.

## 17 · Contributing

Fork the repository, create a feature branch, make changes, test locally and submit a pull request. Do not include patient data or private medical records in contributions.

## 18 · License

No license is specified here. Add a license if you intend to grant reuse permissions. Dataset and pretrained model terms remain applicable independently.

---

**Radivexa AI — Explainable medical imaging research using deep learning.**
