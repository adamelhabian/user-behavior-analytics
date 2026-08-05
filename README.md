# User Behavior Analytics Platform

An end-to-end Machine Learning web application that analyzes e-commerce user behavior data and predicts whether a user is likely to perform a purchase action.

---

## 📌 Project Overview

This project demonstrates the complete Machine Learning lifecycle in a simplified, highly efficient architecture:
1. **Data Collection & Cleaning**: Handles missing values, duplicates, and data type coercion directly using Pandas, and drops data-leakage features.
2. **Feature Engineering & EDA**: Exploratory data analysis, categorical encoding, standard feature scaling, and derived feature creation to improve predictive power.
3. **Machine Learning Development**: Automatically trains and compares multiple models including Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost, selecting the best one for varied probabilistic predictions (Logistic Regression).
4. **Detailed Evaluation**: Generates a full classification report, confusion matrix, and saves artifacts for deployment.
5. **FastAPI Backend**: REST API for real-time inference with strict input validation via Pydantic, dynamic loading of model artifacts (scaler, encoders, feature order).
6. **Interactive Frontend**: Modern, responsive UI with glassmorphism aesthetics and an animated probability gauge.

---

## 🛠️ Technology Stack

- **Machine Learning**: Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Joblib, Jupyter
- **Backend**: FastAPI, Uvicorn, Pydantic
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla ES6+)
- **Version Control**: Git

---

## 📁 Project Structure

The project has been streamlined for maximum readability and minimal clutter:

```text
user-behavior-analytics/
├── data/
│   ├── raw/                      
│   └── processed/                
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_evaluation.ipynb
├── scripts/
│   └── backend_pipeline.py      
├── models/
│   ├── model.joblib              
│   ├── scaler.joblib             
│   ├── encoders.joblib           
│   └── feature_order.joblib
├── backend/
│   ├── main.py                   
│   ├── routes/
│   │   └── prediction.py         
│   ├── services/
│   │   └── ml_service.py         
│   └── schemas/
│       └── prediction.py         
├── frontend/
│   ├── index.html                
│   ├── style.css                 
│   └── script.js                 
├── requirements.txt              
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### 1. Prerequisites & Virtual Environment

```bash
# Clone the repository
git clone https://github.com/<your-username>/user-behavior-analytics.git
cd user-behavior-analytics

# Create and activate virtual environment
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Linux / macOS
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the Model

You can either run the complete data processing, feature engineering, and model training pipeline from scratch via the provided script:

```bash
python scripts/backend_pipeline.py
```

Or you can step through the interactive notebooks in the `notebooks/` directory:
- `01_data_collection.ipynb`
- `02_feature_engineering.ipynb`
- `03_model_training.ipynb`
- `04_evaluation.ipynb`

This will train models, evaluate them, and save the artifacts (`model.joblib`, `scaler.joblib`, `encoders.joblib`, `feature_order.joblib`) into the `models/` directory, ready for the API to consume.

---

## 🌐 Running the Web Application

The application is served by a **FastAPI** backend, which also hosts the static HTML/JS/CSS frontend.

### Start the Application

1. Start the FastAPI backend:
```bash
python -m uvicorn backend.main:app --reload
```

2. **Access the Web Interface:**
Open your browser and navigate to:
**[http://localhost:8000/app/](http://localhost:8000/app/)**

*(Note: The API documentation is available at `http://localhost:8000/docs`)*
