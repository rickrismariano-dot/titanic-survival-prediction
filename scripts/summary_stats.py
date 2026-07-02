"""Runs the modeling pipeline and prints the headline results for the README."""
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv(Path(__file__).parent.parent / "data" / "titanic.csv")
data = df.copy()
data["Age"] = data["Age"].fillna(data["Age"].median())
data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])
data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
data["IsAlone"] = (data["FamilySize"] == 1).astype(int)
data["Sex"] = data["Sex"].map({"male": 0, "female": 1}).astype(int)
data = pd.get_dummies(data, columns=["Embarked"], prefix="Emb")
data = data.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])
emb = [c for c in data.columns if c.startswith("Emb_")]
data[emb] = data[emb].astype(int)

X = data.drop(columns="Survived")
y = data["Survived"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

lr = LogisticRegression(max_iter=1000, random_state=42).fit(Xtr, ytr)
rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(Xtr, ytr)

lr_acc = accuracy_score(yte, lr.predict(Xte))
rf_acc = accuracy_score(yte, rf.predict(Xte))
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

print(f"logreg_acc={lr_acc:.3f} ({lr_acc:.1%})")
print(f"rf_acc={rf_acc:.3f} ({rf_acc:.1%})")
print(f"best={'Random Forest' if rf_acc>=lr_acc else 'Logistic Regression'}")
print(f"top_features={list(imp.head(4).index)}")
print("importances:")
print(imp.head(6).round(3).to_string())
