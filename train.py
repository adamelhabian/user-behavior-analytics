"""
Train script for User Behavior Analytics project.

Loads raw data, executes cleaning and feature engineering, trains
all baseline models, selects the best model, and saves the trained
artefacts to disk.
"""

from src.data_processing import clean_data, load_dataset
from src.evaluation import generate_classification_report, plot_confusion_matrix
from src.feature_engineering import prepare_training_data
from src.model_training import (
    compare_models,
    save_model,
    select_best_model,
    split_data,
)
from src.utils import MODELS_DIR, setup_logger

logger = setup_logger(__name__)


def main():
    logger.info("=== 🚀 Starting Model Training Pipeline ===")

    # 1. Load Data
    raw_df = load_dataset()

    # 2. Clean Data
    clean_df = clean_data(raw_df)

    # 3. Feature Engineering & Preparation
    X, y = prepare_training_data(clean_df, save=True)

    # 4. Train/Test Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 5. Model Comparison
    results = compare_models(X_train, y_train, X_test, y_test)

    # 6. Select Best Model
    best_name, best_model = select_best_model(results, metric="f1_score")

    # 7. Evaluate Best Model
    y_pred = best_model.predict(X_test)
    report = generate_classification_report(y_test, y_pred)
    plot_confusion_matrix(
        y_test, y_pred, save_path=MODELS_DIR / "confusion_matrix.png"
    )

    # 8. Save Best Model
    save_model(best_model)

    logger.info("=== ✅ Pipeline Execution Complete ===")


if __name__ == "__main__":
    main()
