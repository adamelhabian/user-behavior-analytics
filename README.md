# User Behavior Analytics Platform

An end-to-end Machine Learning web application that analyzes e-commerce user behavior data and predicts whether a user is likely to perform a purchase action.

---

## 📌 Project Overview

This project demonstrates the complete Machine Learning lifecycle in a simplified, highly efficient architecture:
1. **Data Processing & Cleaning**: Handles missing values, duplicates, and data type coercion directly using Pandas.
2. **Feature Engineering**: Categorical encoding, standard feature scaling, and derived feature creation to improve predictive power.
3. **Machine Learning Development**: Automatically trains and compares multiple models including Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost, selecting the absolute best one based on F1-Score.
4. **FastAPI Backend**: REST API for real-time inference with strict input validation via Pydantic.
5. **Interactive Frontend**: Modern, responsive UI with glassmorphism aesthetics and an animated probability gauge.

---

## 🛠️ Technology Stack

- **Machine Learning**: Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Joblib
- **Backend**: FastAPI, Uvicorn, Pydantic
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla ES6+)
- **Version Control**: Git

---

## 📁 Project Structure

The project has been streamlined for maximum readability and minimal clutter:

```text
user-behavior-analytics/
├── data/
│   ├── raw/                      # Raw Ecommerce.csv dataset
│   └── processed/                # Post-pipeline processed CSV
├── notebooks/
│   └── simple_pipeline.ipynb     # Interactive, end-to-end scratch notebook
├── scripts/
│   └── backend_pipeline.py       # Standalone training script for backend prep
├── models/
│   ├── model.joblib              # The best selected ML model
│   ├── scaler.joblib             # Feature scaler
│   └── encoders.joblib           # Categorical label encoders
├── backend/
│   ├── main.py                   # FastAPI application entry point
│   ├── routes/
│   │   └── prediction.py         # Prediction API endpoints
│   ├── services/
│   │   └── ml_service.py         # Data preparation and ML inference logic
│   └── schemas/
│       └── prediction.py         # Pydantic validation schemas
├── frontend/
│   ├── index.html                # Main UI
│   ├── style.css                 # Glassmorphism styling
│   └── script.js                 # API interaction logic
├── requirements.txt              # Python dependencies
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

To run the complete data processing, feature engineering, and model training pipeline from scratch:

```bash
python scripts/backend_pipeline.py
```

This will automatically evaluate multiple models, select the best one, and save the model alongside the preprocessed dataset into the `models/` and `data/` directories, ready for the API to consume.

*(Alternatively, you can run the cells in `notebooks/simple_pipeline.ipynb` to view the steps interactively.)*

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
