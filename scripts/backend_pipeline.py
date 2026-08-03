"""
Backend Data Pipeline
---------------------
Simple standalone script that processes data using pandas and scikit-learn,
compares multiple models, and saves the best one along with artifacts for backend usage.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap

# Models for comparison
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier

from sklearn.metrics import classification_report, accuracy_score, f1_score

def run():
    print("=== Starting Simple Backend Pipeline ===")
    
    # 1. Load Data
    data_path = Path(__file__).parent.parent / "data" / "raw" / "Ecommerce.csv"
    df = pd.read_csv(data_path)
    print(f"Loaded data: {df.shape}")
    
    # 2. Basic Cleaning
    df = df.drop_duplicates()
    
    # Handle missing values
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64']:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])
            
    # Drop identifiers and text
    drop_cols = ["customer_id", "session_id", "product_id", "visit_date", "review_text"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    # 3. Feature Engineering
    if "pages_viewed" in df.columns and "time_on_site_sec" in df.columns:
        df["engagement_score"] = df["pages_viewed"] * df["time_on_site_sec"]
    if "discount_amount" in df.columns and "unit_price" in df.columns and "quantity" in df.columns:
        df["discount_ratio"] = df["discount_amount"] / (df["unit_price"] * df["quantity"] + 1)
    if "revenue" in df.columns and "pages_viewed" in df.columns:
        df["revenue_per_page"] = df["revenue"] / (df["pages_viewed"] + 1)
    if "revenue" in df.columns:
        df["is_high_value"] = (df["revenue"] > df["revenue"].median()).astype(int)

    # 4. Encoding
    cat_cols = ["device_type", "user_type", "marketing_channel", "product_category", 
                "payment_method", "visit_season", "session_duration_bucket"]
    
    encoders = {}
    for col in cat_cols:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
            
    # 5. Split Features & Target
    target = "purchased"
    y = df[target]
    X = df.drop(columns=[target])
    
    # 6. Scaling
    num_cols = ["unit_price", "quantity", "discount_percent", "discount_amount", 
                "revenue", "pages_viewed", "time_on_site_sec", "added_to_cart", 
                "cart_abandoned", "rating", "review_helpful_votes", "visit_day", 
                "visit_month", "visit_weekday", "revenue_normalized", "location",
                "engagement_score", "discount_ratio", "revenue_per_page"]
    
    # Only scale columns that exist in X
    scale_cols = [c for c in num_cols if c in X.columns]
    
    scaler = StandardScaler()
    X[scale_cols] = scaler.fit_transform(X[scale_cols])
    
    # 7. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    
    # 8. Train & Compare Models
    print("\nTraining and comparing models...")
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    
    best_model_name = None
    best_model = None
    best_f1 = 0
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        print(f"{name} -> Accuracy: {acc:.4f} | F1-Score: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model
            
    print(f"\n--- Best Model Selected: {best_model_name} (F1: {best_f1:.4f})")
    
    # 9. Evaluate Best Model
    y_pred = best_model.predict(X_test)
    print("\nClassification Report for Best Model:\n", classification_report(y_test, y_pred))
    
    # 10. Save Artifacts for Backend
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(exist_ok=True)
    
    joblib.dump(best_model, models_dir / "model.joblib")
    joblib.dump(scaler, models_dir / "scaler.joblib")
    if encoders:
        joblib.dump(encoders, models_dir / "encoders.joblib")
        
    # Save processed data as well
    processed_dir = Path(__file__).parent.parent / "data" / "processed"
    processed_dir.mkdir(exist_ok=True)
    pd.concat([X, y], axis=1).to_csv(processed_dir / "processed_data.csv", index=False)
    
    # 11. Generate Decision Boundary Visualization for Frontend
    print("\nGenerating Decision Boundary Visualization...")
    feat1 = "pages_viewed"
    feat2 = "revenue"
    
    if feat1 in X.columns and feat2 in X.columns:
        X_vis = X_train[[feat1, feat2]]
        y_vis = y_train
        
        clf_vis = DecisionTreeClassifier(max_depth=4, random_state=42)
        clf_vis.fit(X_vis, y_vis)
        
        plt.figure(figsize=(10, 6))
        
        x_min, x_max = X_test[feat1].min() - 0.5, X_test[feat1].max() + 0.5
        y_min, y_max = X_test[feat2].min() - 0.5, X_test[feat2].max() + 0.5
        hx = (x_max - x_min) / 200.0
        hy = (y_max - y_min) / 200.0
        xx, yy = np.meshgrid(np.arange(x_min, x_max, hx), np.arange(y_min, y_max, hy))
        
        Z = clf_vis.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        cmap_light = ListedColormap(['#f87171', '#34d399']) # red and green
        cmap_bold  = ListedColormap(['#991b1b', '#065f46'])
        plt.contourf(xx, yy, Z, alpha=0.3, cmap=cmap_light)
        
        plt.scatter(X_test[feat1], X_test[feat2], c=y_test, cmap=cmap_bold, edgecolor='k', s=20, alpha=0.8)
        
        plt.xlim(xx.min(), xx.max())
        plt.ylim(yy.min(), yy.max())
        plt.title("Decision Boundary (Pages Viewed vs Revenue)")
        plt.xlabel(f"{feat1} (Scaled)")
        plt.ylabel(f"{feat2} (Scaled)")
        
        frontend_dir = Path(__file__).parent.parent / "frontend"
        plt.savefig(frontend_dir / "decision_boundary.png", dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved decision_boundary.png to frontend directory.")
    
    print("\n=== Pipeline Complete: Best Model and Preprocessors saved to models/ ===")

if __name__ == "__main__":
    run()
