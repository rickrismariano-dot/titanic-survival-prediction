"""Quick one-off inspection of the raw Titanic data to guide the notebook."""
import pandas as pd
from pathlib import Path

df = pd.read_csv(Path(__file__).parent.parent / "data" / "titanic.csv")
print("Shape:", df.shape)
print("\nMissing values per column:\n", df.isnull().sum())
print("\nOverall survival rate: {:.1%}".format(df["Survived"].mean()))
print("\nSurvival by sex:\n", df.groupby("Sex")["Survived"].mean())
print("\nSurvival by class:\n", df.groupby("Pclass")["Survived"].mean())
print("\nEmbarked values:", df["Embarked"].dropna().unique())
