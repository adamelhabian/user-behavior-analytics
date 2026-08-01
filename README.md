# User Behavior Analytics Platform

An end-to-end Machine Learning web application that analyzes e-commerce user behavior data and predicts whether a user is likely to perform a purchase action.

---

## 📌 Project Overview

This project demonstrates the complete Machine Learning lifecycle:
1. **Data Processing & Cleaning**: Handles missing values, duplicates, and data type coercion.
2. **Exploratory Data Analysis (EDA)**: Statistical analysis and feature visualization.
3. **Feature Engineering**: Categorical encoding, standard feature scaling, and derived feature creation.
4. **Machine Learning Development**: Models evaluated include Logistic Regression, Decision Tree, and Random Forest.
5. **FastAPI Backend**: REST API for real-time inference with input validation via Pydantic.
6. **Interactive Frontend**: Modern, responsive UI with glassmorphism aesthetics and animated probability gauge.
7. **Automated Testing**: Unit and integration test suite using `pytest` and `httpx`.

---

## 🛠️ Technology Stack

- **Machine Learning**: Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib
- **Backend**: FastAPI, Uvicorn, Pydantic
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla ES6+)
- **Testing & Tools**: Pytest, HTTPX, Git

---

## 📁 Project Structure

```text
user-behavior-analytics/
├── data/
│   ├── raw/
│   │   └── Ecommerce.csv
│   └── processed/
│       └── processed_data.csv
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   └── 04_model_training.ipynb
├── src/
│   ├── data_processing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── evaluation.py
│   └── utils.py
├── models/
│   ├── model.joblib
│   ├── scaler.joblib
│   └── encoders.joblib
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
├── tests/
│   ├── test_data_processing.py
│   ├── test_model.py
│   └── test_api.py
├── train.py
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

To run the complete data processing, feature engineering, and model training pipeline:

```bash
python train.py
```

This will save the best-performing model to `models/model.joblib` and the preprocessed dataset to `data/processed/processed_data.csv`.

---

## 🌐 Running the Web Application

Start the FastAPI development server:

```bash
uvicorn backend.main:app --reload --port 8000
```

- **Interactive API Documentation (Swagger)**: Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Frontend Dashboard**: Open [http://127.0.0.1:8000/app/](http://127.0.0.1:8000/app/) in your browser.

---

## 🧪 Running Tests

Execute the automated test suite with pytest:

```bash
pytest tests/ -v
```
