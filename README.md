# 🚢 Titanic Survival Prediction

My first **machine-learning** project: a classifier that predicts whether a
passenger survived the Titanic disaster, and — just as importantly — explains
*what drove* survival. Built with Python, pandas, and scikit-learn.

> **Portfolio project #3 by Rickris Mariano.** Where [project #1](https://github.com/rickrismariano-dot/ecommerce-sales-analysis)
> and [project #2](https://github.com/rickrismariano-dot/video-game-sales-analysis)
> *described* data, this one *predicts* an outcome using supervised learning.

**📂 Data source:** [Titanic Dataset](https://www.kaggle.com/datasets/yasserh/titanic-dataset)
by M Yasser H on Kaggle (**CC0 Public Domain**) — 891 passengers with a known
`Survived` label.

---

## 🎯 Results

| Model | Test Accuracy |
|---|---|
| **Random Forest** ⭐ | **81.0%** |
| Logistic Regression | 80.4% |

*Accuracy measured on a held-out 20% test set the models never saw during
training.*

**Top predictors of survival** (Random Forest feature importance):

| Rank | Feature | Why it matters |
|---|---|---|
| 1 | **Fare** | A proxy for wealth/class — richer passengers fared better |
| 2 | **Sex** | Women survived at 74% vs 19% for men |
| 3 | **Age** | Children were prioritized ("women and children first") |
| 4 | **Pclass** | 1st class 63% survival vs 3rd class 24% |

---

## 📈 Visualizations

### Survival by Sex & Class — the core pattern
![Survival by Sex and Class](images/survival_by_sex_class.png)

### Age Distribution: Survivors vs Non-survivors
![Age Distribution](images/age_distribution.png)

### Model Accuracy Comparison
![Model Comparison](images/model_comparison.png)

### Confusion Matrices — where each model is right and wrong
![Confusion Matrices](images/confusion_matrices.png)

### Feature Importance — what drove the predictions
![Feature Importance](images/feature_importance.png)

---

## 🧰 Tools Used

- **Python 3.11**
- **pandas / NumPy** — data cleaning & feature engineering
- **scikit-learn** — train/test split, Logistic Regression, Random Forest, metrics
- **Matplotlib & Seaborn** — visualization
- **Jupyter Notebook** — analysis environment

---

## 📁 Project Structure

```
titanic-survival-prediction/
├── data/
│   └── titanic.csv               # real Kaggle dataset (891 passengers)
├── notebooks/
│   └── titanic_prediction.ipynb  # the full ML workflow — start here
├── scripts/
│   ├── build_notebook.py         # builds the notebook structure
│   ├── inspect_data.py           # quick data-quality check
│   └── summary_stats.py          # runs the pipeline, prints results
├── images/                       # exported charts
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run It Yourself

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the Titanic dataset from Kaggle (link above) into data/titanic.csv

# 3. Open the analysis
jupyter notebook notebooks/titanic_prediction.ipynb
```

---

## 🔍 The Machine-Learning Workflow

1. **Explore** — survival rates by sex, class, and age.
2. **Clean & engineer features** — fill missing Age (median) & Embarked (mode);
   drop the too-sparse Cabin; encode Sex/Embarked as numbers; engineer
   `FamilySize` and `IsAlone`.
3. **Split** — 80/20 train/test split, stratified so the survival ratio is
   preserved, so the model is graded on data it never saw.
4. **Train** — Logistic Regression (simple baseline) and Random Forest (ensemble).
5. **Evaluate** — accuracy, confusion matrices, and a precision/recall report.
6. **Interpret** — feature importance reveals *why* the model predicts as it does.

### Key ML concepts demonstrated
- **Train/test split** and why it prevents a model from "cheating."
- **Encoding categorical data** so models can use text columns.
- **Model comparison** — a simple vs a complex model on the same data.
- **Reading a confusion matrix** and precision/recall.

---

*This project rounds out my portfolio with predictive modeling — showing I can
not only analyze data, but build and evaluate a model that acts on it.*
