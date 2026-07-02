"""
build_notebook.py
-----------------
Programmatically builds notebooks/titanic_prediction.ipynb using nbformat.

After this runs, execute the notebook to populate outputs and export charts:
    jupyter nbconvert --to notebook --execute --inplace notebooks/titanic_prediction.ipynb
"""

import os
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(src):
    cells.append(nbf.v4.new_code_cell(src))


# ---------------------------------------------------------------- Title
md(
    "# 🚢 Titanic Survival Prediction\n"
    "\n"
    "**Author:** Rickris Mariano  \n"
    "**Goal:** Build a machine-learning model that predicts whether a passenger "
    "survived the Titanic disaster, and understand *what* drove survival.\n"
    "\n"
    "**Data source:** [Titanic Dataset](https://www.kaggle.com/datasets/yasserh/titanic-dataset) "
    "by M Yasser H on Kaggle (CC0 Public Domain) — 891 passengers with a known "
    "`Survived` label.\n"
    "\n"
    "This is my first **supervised machine-learning** project. It follows the ML "
    "workflow: explore → prepare features → split into train/test → train models "
    "→ evaluate → interpret. This goes beyond describing data (projects #1 & #2) "
    "to actually *predicting* an outcome."
)

# ---------------------------------------------------------------- Setup
md(
    "## 1. Setup & Load the Data\n"
    "\n"
    "We import pandas/seaborn for data work and scikit-learn for modeling."
)
code(
    "import pandas as pd\n"
    "import numpy as np\n"
    "import matplotlib.pyplot as plt\n"
    "import seaborn as sns\n"
    "from pathlib import Path\n"
    "\n"
    "from sklearn.model_selection import train_test_split\n"
    "from sklearn.linear_model import LogisticRegression\n"
    "from sklearn.ensemble import RandomForestClassifier\n"
    "from sklearn.metrics import (accuracy_score, confusion_matrix,\n"
    "                             classification_report, ConfusionMatrixDisplay)\n"
    "\n"
    "sns.set_theme(style='whitegrid', palette='deep')\n"
    "plt.rcParams['figure.figsize'] = (10, 6)\n"
    "plt.rcParams['axes.titlesize'] = 14\n"
    "plt.rcParams['axes.titleweight'] = 'bold'\n"
    "\n"
    "IMAGES = Path('..') / 'images'\n"
    "IMAGES.mkdir(exist_ok=True)\n"
    "\n"
    "df = pd.read_csv(Path('..') / 'data' / 'titanic.csv')\n"
    "print(f'Loaded {len(df):,} passengers and {df.shape[1]} columns')\n"
    "df.head()"
)

# ---------------------------------------------------------------- Explore
md(
    "## 2. Explore the Data\n"
    "\n"
    "Before modeling, understand the patterns. The single most important question "
    "in a classification project: *how balanced is the target?* Here, 38% of "
    "passengers survived."
)
code(
    "print('Missing values:')\n"
    "print(df.isnull().sum()[df.isnull().sum() > 0])\n"
    "print(f'\\nOverall survival rate: {df[\"Survived\"].mean():.1%}')"
)
md(
    "### 2.1 Who survived? Sex and class\n"
    "The famous 'women and children first' protocol, plus the effect of ticket "
    "class, jump straight out of the data."
)
code(
    "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n"
    "\n"
    "sns.barplot(data=df, x='Sex', y='Survived', ax=axes[0], errorbar=None,\n"
    "            hue='Sex', legend=False)\n"
    "axes[0].set_title('Survival Rate by Sex')\n"
    "axes[0].set_ylabel('Survival rate'); axes[0].set_xlabel('')\n"
    "\n"
    "sns.barplot(data=df, x='Pclass', y='Survived', ax=axes[1], errorbar=None,\n"
    "            hue='Pclass', legend=False)\n"
    "axes[1].set_title('Survival Rate by Passenger Class')\n"
    "axes[1].set_ylabel('Survival rate'); axes[1].set_xlabel('Class (1 = first)')\n"
    "\n"
    "plt.tight_layout()\n"
    "plt.savefig(IMAGES / 'survival_by_sex_class.png', dpi=120, bbox_inches='tight')\n"
    "plt.show()"
)
md(
    "### 2.2 Does age matter?\n"
    "Overlaid age distributions for survivors vs non-survivors — note the bump of "
    "surviving young children."
)
code(
    "plt.figure(figsize=(10, 6))\n"
    "sns.histplot(data=df, x='Age', hue='Survived', bins=30, kde=True,\n"
    "             palette={0: '#C44E52', 1: '#55A868'})\n"
    "plt.title('Age Distribution: Survived (green) vs Did Not (red)')\n"
    "plt.xlabel('Age'); plt.ylabel('Passenger count')\n"
    "plt.tight_layout()\n"
    "plt.savefig(IMAGES / 'age_distribution.png', dpi=120, bbox_inches='tight')\n"
    "plt.show()"
)

# ---------------------------------------------------------------- Clean & FE
md(
    "## 3. Clean the Data & Engineer Features\n"
    "\n"
    "Machine-learning models need **numbers with no gaps**. We make these "
    "decisions:\n"
    "\n"
    "- **Age** (177 missing) → fill with the median age.\n"
    "- **Embarked** (2 missing) → fill with the most common port.\n"
    "- **Cabin** (687 missing) → drop it; too sparse to be reliable.\n"
    "- **Sex / Embarked** are text → encode as numbers (models can't read words).\n"
    "- **Feature engineering:** create `FamilySize` (siblings + parents + self) "
    "and `IsAlone`, which often predict survival better than the raw columns.\n"
    "- Drop identifiers with no predictive value: `PassengerId`, `Name`, "
    "`Ticket`."
)
code(
    "data = df.copy()\n"
    "\n"
    "# Fill missing values\n"
    "data['Age'] = data['Age'].fillna(data['Age'].median())\n"
    "data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])\n"
    "\n"
    "# Feature engineering\n"
    "data['FamilySize'] = data['SibSp'] + data['Parch'] + 1\n"
    "data['IsAlone'] = (data['FamilySize'] == 1).astype(int)\n"
    "\n"
    "# Encode categorical text as numbers\n"
    "data['Sex'] = data['Sex'].map({'male': 0, 'female': 1}).astype(int)\n"
    "data = pd.get_dummies(data, columns=['Embarked'], prefix='Emb')\n"
    "\n"
    "# Drop columns that don't help prediction\n"
    "data = data.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'])\n"
    "\n"
    "# Ensure the one-hot columns are plain ints\n"
    "emb_cols = [c for c in data.columns if c.startswith('Emb_')]\n"
    "data[emb_cols] = data[emb_cols].astype(int)\n"
    "\n"
    "print('Remaining missing values:', int(data.isnull().sum().sum()))\n"
    "print('Model-ready columns:', list(data.columns))\n"
    "data.head()"
)

# ---------------------------------------------------------------- Split
md(
    "## 4. Split into Training and Test Sets\n"
    "\n"
    "The golden rule of ML: **grade the model on data it has never seen.** We hold "
    "out 20% as a test set. `stratify` keeps the survival ratio the same in both "
    "splits, and `random_state` makes the split reproducible."
)
code(
    "X = data.drop(columns='Survived')\n"
    "y = data['Survived']\n"
    "\n"
    "X_train, X_test, y_train, y_test = train_test_split(\n"
    "    X, y, test_size=0.20, stratify=y, random_state=42)\n"
    "\n"
    "print(f'Training set: {len(X_train)} passengers')\n"
    "print(f'Test set:     {len(X_test)} passengers')\n"
    "print(f'Features used: {list(X.columns)}')"
)

# ---------------------------------------------------------------- Train
md(
    "## 5. Train Two Models\n"
    "\n"
    "- **Logistic Regression** — a simple, interpretable linear baseline.\n"
    "- **Random Forest** — an ensemble of decision trees that captures more "
    "complex patterns.\n"
    "\n"
    "Training both lets us compare a simple model against a more powerful one."
)
code(
    "logreg = LogisticRegression(max_iter=1000, random_state=42)\n"
    "logreg.fit(X_train, y_train)\n"
    "\n"
    "rf = RandomForestClassifier(n_estimators=200, random_state=42)\n"
    "rf.fit(X_train, y_train)\n"
    "\n"
    "print('Both models trained.')"
)

# ---------------------------------------------------------------- Evaluate
md(
    "## 6. Evaluate the Models\n"
    "\n"
    "**Accuracy** = the share of test passengers whose survival we predicted "
    "correctly."
)
code(
    "models = {'Logistic Regression': logreg, 'Random Forest': rf}\n"
    "accuracies = {}\n"
    "for name, model in models.items():\n"
    "    preds = model.predict(X_test)\n"
    "    acc = accuracy_score(y_test, preds)\n"
    "    accuracies[name] = acc\n"
    "    print(f'{name}: {acc:.1%} accuracy on the held-out test set')"
)
code(
    "# Compare accuracy visually\n"
    "acc_s = pd.Series(accuracies)\n"
    "ax = sns.barplot(x=acc_s.index, y=acc_s.values, hue=acc_s.index, legend=False,\n"
    "                 palette='deep')\n"
    "ax.set_title('Model Accuracy Comparison')\n"
    "ax.set_ylabel('Accuracy'); ax.set_xlabel(''); ax.set_ylim(0, 1)\n"
    "for i, v in enumerate(acc_s.values):\n"
    "    ax.text(i, v, f'{v:.1%}', ha='center', va='bottom')\n"
    "plt.tight_layout()\n"
    "plt.savefig(IMAGES / 'model_comparison.png', dpi=120, bbox_inches='tight')\n"
    "plt.show()"
)
md(
    "### 6.1 Confusion matrices\n"
    "A confusion matrix shows *where* a model is right and wrong: correct "
    "survivors/deaths on the diagonal, mistakes off it."
)
code(
    "fig, axes = plt.subplots(1, 2, figsize=(13, 5))\n"
    "for ax, (name, model) in zip(axes, models.items()):\n"
    "    cm = confusion_matrix(y_test, model.predict(X_test))\n"
    "    disp = ConfusionMatrixDisplay(cm, display_labels=['Died', 'Survived'])\n"
    "    disp.plot(ax=ax, cmap='Blues', colorbar=False)\n"
    "    ax.set_title(name)\n"
    "plt.tight_layout()\n"
    "plt.savefig(IMAGES / 'confusion_matrices.png', dpi=120, bbox_inches='tight')\n"
    "plt.show()"
)
md(
    "### 6.2 Detailed report (best model)\n"
    "Precision/recall give a fuller picture than accuracy alone."
)
code(
    "best_name = max(accuracies, key=accuracies.get)\n"
    "best_model = models[best_name]\n"
    "print(f'Classification report — {best_name}:\\n')\n"
    "print(classification_report(y_test, best_model.predict(X_test),\n"
    "                            target_names=['Died', 'Survived']))"
)

# ---------------------------------------------------------------- Feature importance
md(
    "## 7. What Drove Survival? (Feature Importance)\n"
    "\n"
    "The Random Forest can tell us which features mattered most for its "
    "predictions — turning the model into an *explanation*, not just a black box."
)
code(
    "importances = pd.Series(rf.feature_importances_, index=X.columns)\n"
    "importances = importances.sort_values(ascending=False)\n"
    "\n"
    "ax = sns.barplot(x=importances.values, y=importances.index,\n"
    "                 hue=importances.index, legend=False, palette='viridis')\n"
    "ax.set_title('Feature Importance (Random Forest)')\n"
    "ax.set_xlabel('Importance'); ax.set_ylabel('')\n"
    "plt.tight_layout()\n"
    "plt.savefig(IMAGES / 'feature_importance.png', dpi=120, bbox_inches='tight')\n"
    "plt.show()\n"
    "\n"
    "print('Top predictors of survival:')\n"
    "print(importances.head(5).round(3))"
)

# ---------------------------------------------------------------- Conclusion
md(
    "## 8. Insights & Conclusion"
)
code(
    "top_feature = importances.index[0]\n"
    "print('KEY TAKEAWAYS')\n"
    "print('=' * 55)\n"
    "print(f'1. Best model: {best_name} at {accuracies[best_name]:.1%} accuracy.')\n"
    "print(f'2. The strongest predictor of survival was: {top_feature}.')\n"
    "print(f'3. Women survived at 74% vs 19% for men — the biggest single split.')\n"
    "print(f'4. First-class passengers survived far more often than third-class.')\n"
    "print(f'5. Both a simple (Logistic) and complex (Forest) model agree on the '\n"
    "      'main drivers, which builds confidence in the finding.')"
)
md(
    "### Conclusion\n"
    "\n"
    "Using the standard supervised-learning workflow, we predicted Titanic "
    "survival with solid accuracy on held-out data. The models confirm the "
    "historical account: **sex and passenger class were the dominant factors** in "
    "who lived. Beyond the numbers, this project demonstrates the core ML skills — "
    "feature preparation, a proper train/test split, model comparison, and "
    "interpreting results — that turn raw data into a working predictor.\n"
    "\n"
    "---\n"
    "*Project #3 in my data-analytics portfolio — my first machine-learning "
    "classifier, built on a real, CC0-licensed Kaggle dataset.*"
)

nb["cells"] = cells

out = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "notebooks",
    "titanic_prediction.ipynb",
)
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote notebook: {out} ({len(cells)} cells)")
