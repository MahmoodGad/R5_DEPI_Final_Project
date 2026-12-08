import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("../data/processed/Telco_Customer_Churn_Cleaned.csv")

y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn", "customerID"])

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

prep = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

pipe = Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=2000, random_state=42))])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
search = GridSearchCV(pipe, {"model__C": [0.01, 0.1, 1, 10, 100]}, cv=cv, scoring="accuracy", n_jobs=-1)
search.fit(X_train, y_train)

best = search.best_estimator_
acc = accuracy_score(y_test, best.predict(X_test))
print("Best params:", search.best_params_, "| Test accuracy:", round(acc, 4))

joblib.dump(best, "model.joblib")

meta = {"accuracy": acc, "num": {}, "cat": {}}
for c in num_cols:
    meta["num"][c] = {
        "min": float(X[c].min()), "max": float(X[c].max()),
        "median": float(X[c].median()),
        "is_int": bool((X[c].dropna() % 1 == 0).all()),
    }
for c in cat_cols:
    meta["cat"][c] = sorted(X[c].dropna().astype(str).unique().tolist())
with open("meta.json", "w") as f:
    json.dump(meta, f)
print("Saved model.joblib and meta.json")
