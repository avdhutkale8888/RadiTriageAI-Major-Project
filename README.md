# RadiTriageAI
### AI-Assisted Chest X-ray Triage — Research Prototype

RadiTriageAI is an educational and research-oriented application exploring deep-learning-based analysis of chest X-ray images. It combines a web application with an AI inference pipeline designed to produce multi-label predictions and visual explanations.

> **Disclaimer:** RadiTriageAI is a research prototype, not a clinically validated medical device. Its outputs must not replace professional medical evaluation, diagnosis, or treatment.

## Features

- Chest X-ray image analysis workflow
- Multi-label predictions for thoracic findings
- Model-generated confidence scores
- Grad-CAM-based visual explanations
- Patient records and prediction history
- Research evaluation and model-comparison utilities
- Web interface for interacting with the application

Feature availability depends on the application configuration and the availability of required model files and data.

## Technology Stack

**Backend and machine learning**
- Python
- FastAPI
- PyTorch and Torchvision
- OpenCV and NumPy
- SQLAlchemy and SQLite
- Grad-CAM-based explainability

**Frontend**
- React
- Vite
- React Router
- Recharts

## Repository Structure

- `backend/` — API, inference, and application logic
- `frontend/` — React user interface
- `tests/` — Automated tests
- `data/` — Local datasets and uploaded images; data files are excluded from Git
- `models/` — Local model files and checkpoints; excluded from Git
- `experiments/` — Local experiment artifacts; excluded from Git

Additional scripts support research experiments and evaluation workflows.

## Requirements

- Python compatible with the dependencies in `requirements.txt`
- Node.js and npm
- Git
- Trained model checkpoints and datasets for workflows that require them

The repository does not include the CheXpert dataset or trained model checkpoints. Obtain these separately and comply with their applicable licensing and usage conditions.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/avdhutkale8888/RadiTriageAI-Major-Project.git

cd RadiTriageAI-Major-Project
```

### 2. Set up Python

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use a Python version compatible with the pinned dependencies and your operating system.

### 3. Configure environment variables

If required by your configuration, create a local `.env` file and add the necessary settings. Never commit credentials, secret keys, or private configuration values.

### 4. Install and build the frontend

```bash
cd frontend
npm ci
npm run build
```

### 5. Configure datasets and model checkpoints

Place the required datasets and trained checkpoints in the locations expected by the application's model-loading code and configuration.

These files are excluded from the repository. Check the relevant code for expected paths, label order, and checkpoint formats.

### 6. Start the backend

From the project root:

```bash
python -m uvicorn backend.main:app --reload
```

Additional configuration or environment variables may be required.

### 7. Start the frontend

In a separate terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open the local address printed by Vite.

## Testing

Run the Python test suite from the project root:

```bash
python -m pytest -q
```

Build the frontend:

```bash
cd frontend
npm run build
```

Some inference and explainability workflows require local datasets and checkpoints. Passing automated tests does not establish clinical safety or diagnostic accuracy.

## Research and Evaluation

The repository contains scripts for model evaluation, ensemble experiments, threshold analysis, and related research workflows.

Distinguish between training results, validation results used for model selection, independent test-set evaluation, and external or clinical validation. Results from a development or validation set do not, by themselves, establish generalization to new patients or clinical readiness.

Evaluation reports should document data splits, patient-level separation, metrics, threshold-selection procedures, and limitations.

## Data Privacy and Security

Datasets, uploaded images, databases, trained checkpoints, generated outputs, and local experiment artifacts are excluded from version control by the project's ignore rules.

Before using real patient data, ensure appropriate authorization and comply with applicable privacy and institutional requirements. Never upload identifiable medical information to a public repository.

## Limitations

- This project is intended for educational and research purposes.
- Predictions may be incorrect, incomplete, or misleading.
- Confidence scores and Grad-CAM visualizations do not independently establish diagnostic correctness.
- Clinical safety and effectiveness have not been established.
- Do not use this prototype to make clinical decisions.

## License

No license is currently specified. Unless a license is added, do not assume the code is available for unrestricted reuse or redistribution.
