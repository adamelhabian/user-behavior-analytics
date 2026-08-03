import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    print("Starting EDA generation...")
    # Create frontend directory reference
    frontend_dir = Path(__file__).parent.parent / "frontend"
    frontend_dir.mkdir(exist_ok=True)

    # Load data
    data_path = Path(__file__).parent.parent / "data" / "raw" / "Ecommerce.csv"
    if not data_path.exists():
        print(f"Data file not found at {data_path}")
        return
        
    df = pd.read_csv(data_path)

    # 1. Count Plot
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x='purchased', palette='Set2')
    plt.title('Purchase Distribution')
    plt.savefig(frontend_dir / 'eda_countplot.png', bbox_inches='tight')
    plt.close()

    # 2. Correlation Heatmap
    plt.figure(figsize=(10,8))
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    sns.heatmap(numeric_df.corr(), annot=False, cmap='coolwarm')
    plt.title('Feature Correlation Heatmap')
    plt.savefig(frontend_dir / 'eda_correlation.png', bbox_inches='tight')
    plt.close()

    # 3. Boxplot
    plt.figure(figsize=(6,4))
    sns.boxplot(data=df, x='purchased', y='time_on_site_sec', palette='Set2')
    plt.title('Time on Site by Purchase Status')
    plt.savefig(frontend_dir / 'eda_boxplot.png', bbox_inches='tight')
    plt.close()

    print("EDA plots generated successfully in the frontend folder!")

if __name__ == "__main__":
    main()
