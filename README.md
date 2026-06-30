# 🏦 Bank Loan Approval Prediction — Maximum Loan Amount Predictor

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-337AB7?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

---

## 📌 Project Overview

A **unique** machine learning project that goes beyond simple loan approval/rejection classification. Instead of predicting just "Approved" or "Rejected", this model predicts the **maximum loan amount** a person can get based on their financial profile.

### 💡 How It Works

```
┌─────────────────────────────────────────────────────┐
│  User Profile (income, credit score, etc.)          │
│  + Requested Loan: ₹5,00,000                       │
│                     ↓                               │
│  Model predicts: Max Loan = ₹4,20,000              │
│                     ↓                               │
│  ₹5,00,000 > ₹4,20,000 → ❌ REJECTED               │
│  "You can get up to ₹4,20,000. Reduce your request │
│   or improve your credit score."                    │
└─────────────────────────────────────────────────────┘
```

**Why this approach?**
- More useful than a simple yes/no prediction
- Tells applicants exactly how much they can borrow
- Helps users adjust their applications for approval
- Demonstrates advanced regression modeling skills

---

## 📊 Dataset

- **Size**: 52,000 loan applications × 27 features
- **Source**: Bank loan application records
- **Target**: `Loan_Amount_Requested` (predicted from approved loans)
- **Training subset**: Only approved loans used for regression training

### Key Features

| Feature | Description |
|:---|:---|
| `Annual_Income` | Applicant's yearly income |
| `Credit_Score` | Credit score (300–900) |
| `Outstanding_Debt` | Current outstanding debt |
| `Employment_Status` | Employed / Self-Employed / Unemployed |
| `Loan_Purpose` | Home / Vehicle / Personal / Education / Business |
| `Default_Risk` | Risk score (0–1) |
| + 20 more features | See notebooks for full analysis |

---

## 🤖 Models Compared

| # | Model | Description |
|:--|:---|:---|
| 1 | **Linear Regression** | Baseline, interpretable coefficients |
| 2 | **Decision Tree** | Visualizable, non-linear splits |
| 3 | **Random Forest** | Robust bagging ensemble |
| 4 | **XGBoost** | Gradient boosting (often top performer) |
| 5 | **LightGBM** | Fast gradient boosting |
| 6 | **SVR** | Kernel-based regression |
| 7 | **KNN** | Instance-based prediction |

All models are trained, compared on R², MAE, RMSE, and MAPE. The best model is auto-selected and saved.

---

## 🗂️ Project Structure

```
Bank Project/
├── data/
│   ├── raw/                     # Original dataset
│   └── processed/               # Cleaned & engineered data
├── notebooks/
│   ├── 01_EDA.ipynb             # Exploratory Data Analysis
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Training.ipynb  # Training & evaluation
├── src/
│   ├── data_loader.py           # Data loading utilities
│   ├── preprocessing.py         # Cleaning, encoding, scaling
│   ├── feature_engineering.py   # Feature creation & selection
│   ├── model_training.py        # 7 models + hyperparameter tuning
│   └── evaluation.py            # Metrics & visualizations
├── models/
│   └── best_model.pkl           # Saved best model
├── app/
│   └── streamlit_app.py         # Web prediction interface
├── plots/                       # All saved visualizations
├── main.py                      # CLI pipeline entry point
├── requirements.txt
├── README.md
└── LICENSE
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/bank-loan-approval-prediction.git
cd bank-loan-approval-prediction

# Install dependencies
pip install -r requirements.txt
```

### Run the Full Pipeline

```bash
python main.py
```

This will:
1. Load and inspect the dataset
2. Filter approved loans
3. Preprocess and engineer features
4. Train all 7 models
5. Tune the top 3 with hyperparameter search
6. Evaluate and compare all models
7. Save the best model

### Launch the Web App

```bash
streamlit run app/streamlit_app.py
```

### Run Notebooks

Open the notebooks in Jupyter:

```bash
jupyter notebook notebooks/
```

---

## 📈 Evaluation Metrics

| Metric | Description |
|:---|:---|
| **R² Score** | How well the model explains variance (primary) |
| **MAE** | Average prediction error in ₹ |
| **RMSE** | Root mean squared error (penalizes large errors) |
| **MAPE** | Mean absolute percentage error |
| **Cross-Validation** | 5-fold CV for robustness |

---

## 🖥️ Streamlit Web App

The interactive web app lets users:
- Enter their financial profile (income, credit score, employment, etc.)
- Specify their desired loan amount
- Get instant prediction of their **maximum eligible loan**
- See whether their request would be **Approved** or **Rejected**
- Get suggestions on how to improve eligibility

---

## 🔮 Future Improvements

- [ ] Add more ensemble methods (CatBoost, Stacking)
- [ ] Deploy to cloud (Streamlit Cloud / AWS / Heroku)
- [ ] Add SHAP explanations for individual predictions
- [ ] Implement real-time data pipeline
- [ ] Add user authentication for the web app
- [ ] Mobile-responsive design

---

## 🛠️ Tech Stack

- **Language**: Python 3.10+
- **ML**: scikit-learn, XGBoost, LightGBM
- **Data**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Web App**: Streamlit
- **Serialization**: joblib

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request.

---

⭐ **Star this repo if you found it helpful!**
