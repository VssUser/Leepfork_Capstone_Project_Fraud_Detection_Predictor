# Fraud Detection Predictor

A machine learning web app that predicts whether a financial transaction is fraudulent, built with Python, scikit-learn, and Streamlit.

## Overview

The model is trained on the [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) simulated mobile-money transaction dataset (about 6.3 million transactions, with fraud making up roughly 0.1%).

**Approach**
- **Exploratory analysis:** correlation heatmap, fraud over time, and checks for unusual balance changes.
- **Feature engineering:** `balanceDiffOrig` (sender balance change) and `balanceDiffDest` (receiver balance change).
- **Preprocessing:** `StandardScaler` for numeric features and `OneHotEncoder` for transaction type, combined in a `ColumnTransformer`.
- **Model:** Logistic Regression with balanced class weights to handle the heavy class imbalance.
- **Deployment:** the trained pipeline is saved with `joblib` and loaded in a Streamlit app.

## Results

Evaluated on a held-out test set of 1,908,786 transactions (2,464 fraudulent).

| Threshold | Fraud precision | Fraud recall | Fraud F1 |
|-----------|-----------------|--------------|----------|
| 0.5 (default) | 0.02 | 0.94 | 0.04 |
| 0.9 | 0.09 | 0.76 | 0.17 |

The model catches most fraud but produces many false alarms, which is the expected trade-off with balanced class weights. Raising the decision threshold improves precision at the cost of recall. Tree-based models such as Random Forest or XGBoost are a natural next step.

## Project Structure

```
Leepfork_Capstone_Project_Fraud_Detection_Predictor/
├── Fraud.py                              # Streamlit app
├── Visualization_Model_Training.ipynb    # EDA, feature engineering, training, evaluation
├── fraud_detection_pipeline.pkl          # Trained scikit-learn pipeline
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/VssUser/Leepfork_Capstone_Project_Fraud_Detection_Predictor.git
cd Leepfork_Capstone_Project_Fraud_Detection_Predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run Fraud.py
```

The app opens at `http://localhost:8501`. Choose the transaction type, enter the amount and the sender/receiver balances, and click **Predict**.

## Retraining the Model

The dataset is not included in this repository because of its size (about 470 MB).

1. Download the PaySim dataset from [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) and save it as `AIML Dataset.csv` in the project folder.
2. Open `Visualization_Model_Training.ipynb` and run all cells.
3. The notebook saves the pipeline as `fraud_detection_pipeline.pkl`.

## Notes

- The saved pipeline was trained with a specific scikit-learn version. Use the version listed in `requirements.txt` to avoid compatibility warnings when loading the model.
- The pipeline uses the default 0.5 threshold. The 0.9 results above come from applying `predict_proba(...) > 0.9` manually.
- Only load `.pkl` files you created yourself or trust, since unpickling can execute arbitrary code.
- PaySim is simulated data, so performance on real-world transactions would differ.

## Author

Aryan Yogi ([@VssUser](https://github.com/VssUser))

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib, Streamlit
