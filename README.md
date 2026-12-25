# 🌴 PalmierScan — Intelligent Date Palm Disease Diagnosis Platform

**An AI-powered public platform for date palm disease diagnosis, prediction management and continuous model improvement.**

PalmierScan is the third phase of a three-phase project dedicated to intelligent date palm disease diagnosis. It builds on the AI model developed in Phase 1 and the agricultural management application implemented in Phase 2.

The objective of this phase is to provide an accessible diagnostic platform while introducing a continuous learning workflow to progressively improve the production model.

## 📌 Project Evolution

The project follows three complementary development phases:

### Phase 1 — Dattier Disease Detection

**AI model development and evaluation.**

Development of the deep learning solution for date palm disease classification, including image preprocessing, inference and model evaluation.

Repository: [Dattier Disease Detection](https://github.com/Amine-Lmekkeddem/dattier-ml)

### Phase 2 — Dattier App V2

**AI integration into an agricultural management application.**

Integration of the trained model into a full-stack application providing disease diagnosis, diagnostic history, agricultural management and visualization features.

Repository: [Dattier App V2](https://github.com/Amine-Lmekkeddem/dattier-app-v2)

### Phase 3 — PalmierScan

**Public diagnosis platform with continuous learning.**

Evolution towards a public diagnostic platform with secure administration, prediction review, persistent storage, automatic retraining and model version management.

Repository: [PalmierScan](https://github.com/Amine-Lmekkeddem/dattier-platform)

## 🚀 Main Features

- **Public Diagnosis:** submit a date palm photograph and obtain an AI-assisted diagnosis without creating an account.
- **Diagnostic Results:** visualize the prediction and associated diagnostic information.
- **Dashboard:** monitor platform activity and diagnostic statistics.
- **History:** access previously submitted diagnoses.
- **Predictions Management:** review, validate and correct submitted predictions.
- **Continuous Learning:** enrich the training dataset with validated images and automatically trigger retraining.
- **Model Versions:** monitor model versions, deployment and rollback to previous versions.

## 🖥️ Application Screenshots

### 1. Dashboard

Overview of platform activity and diagnostic statistics.

![PalmierScan Dashboard](docs/screenshots/4_p.png)

### 2. Public Diagnosis Workflow

The diagnostic process is organized into three steps.

**Step 1 — Image submission**

![Diagnosis Step 1](docs/screenshots/1_p.png)

**Step 2 — Image analysis**

![Diagnosis Step 2](docs/screenshots/2_p.png)

**Step 3 — Diagnostic results**

![Diagnosis Step 3](docs/screenshots/3_p.png)

### 3. Diagnostic History

Access previously submitted diagnostic records.

![Diagnostic History](docs/screenshots/6_p.png)

### 4. Predictions Management

Review and manage predictions submitted to the platform.

![Predictions Management](docs/screenshots/5_p.png)

### 5. Continuous Learning

Monitor the collection of validated images and the automatic retraining process.

![Continuous Learning](docs/screenshots/7_p.png)

### 6. Model Version Management

Track deployed model versions and manage model rollback.

![Model Versions](docs/screenshots/8_p.png)

## 🧠 Continuous Learning Workflow

PalmierScan introduces a continuous learning mechanism to improve the model using validated diagnostic data.

The workflow follows these steps:

1. A user submits a date palm image and receives a diagnosis.
2. An administrator reviews the prediction and confirms or corrects its label.
3. The validated image is added to the dataset.
4. When 200 new validated images are collected, an automatic retraining cycle is triggered.
5. The training dataset combines the original training data with validated images.
6. A fixed evaluation subset is reserved to assess model performance.
7. The candidate model and current production model are evaluated on the same evaluation set.
8. The candidate is deployed only when it meets the configured quality criteria.
9. Previous model versions are retained to support rollback.

This approach aims to improve the model progressively while preserving the quality of production predictions.

## 🏗️ System Architecture

```text
PalmierScan/
│
├── frontend/
│   ├── Public interface
│   └── Administrative interface
│
├── backend/
│   ├── app/
│   │   ├── ml/                 # AI inference and model components
│   │   ├── routers/             # Public and admin API endpoints
│   │   ├── services/            # Application business logic
│   │   └── training/            # Continuous learning pipeline
│   │
│   └── tests/
│
├── data/                        # Dataset resources
├── docs/
│   └── screenshots/             # Application screenshots
│
├── storage/                     # Persistent application storage
├── docker-compose.yml
└── README.md
```

## 🛠️ Technology Stack

- **Programming Language:** Python
- **AI / Deep Learning:** PyTorch
- **Backend:** FastAPI
- **Frontend:** HTML, CSS and JavaScript
- **Database:** SQLAlchemy
- **Image Processing:** Pillow and PyTorch
- **Deployment:** Docker and Docker Compose
- **Testing:** Pytest

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/Amine-Lmekkeddem/dattier-platform.git
cd dattier-platform
```

### 2. Configure the backend

```bash
cd backend

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

### 3. Configure environment variables

Create the environment configuration file from `.env.example` and configure the required variables, including administrator credentials and original dataset paths.

### 4. Run the application

```bash
uvicorn app.main:app --reload
```

Access the platform:

- Public interface: http://localhost:8000/
- Administration: http://localhost:8000/admin/

### 5. Create an administrator

```bash
python -m app.cli create-admin --username nom
```

### 6. Run with Docker

From the project root:

```bash
docker compose up --build
```

### 7. Run tests

```bash
pytest backend/tests
```

## 🎯 Project Vision

PalmierScan completes the three-phase development strategy by connecting AI model development, application integration and continuous improvement.

The ultimate goal is to provide an evolving AI-powered solution that supports date palm disease diagnosis through accessible technology, administrative validation and continuous model enhancement.