import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

df = pd.read_csv("../data/processed/Telco_Customer_Churn_Cleaned.csv")

target = "Churn"
y = (df[target] == "Yes").astype(int)
X = df.drop(columns=[target, "customerID"])

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

def build_preprocessor(scale):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])

models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, random_state=42), True,
        {"model__C": [0.01, 0.1, 1, 10, 100]},
    ),
    "SVM": (
        SVC(random_state=42), True,
        {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", 0.01, 0.001]},
    ),
    "KNN": (
        KNeighborsClassifier(), True,
        {"model__n_neighbors": [5, 11, 21, 31, 51], "model__weights": ["uniform", "distance"]},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=42), False,
        {"model__max_depth": [3, 5, 7, 10, None], "model__min_samples_leaf": [1, 10, 30]},
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []
best_params = {}
for name, (clf, scale, grid) in models.items():
    pipe = Pipeline([("prep", build_preprocessor(scale)), ("model", clf)])
    search = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=-1)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    pred = best.predict(X_test)
    if hasattr(best, "predict_proba"):
        scores = best.predict_proba(X_test)[:, 1]
    else:
        scores = best.decision_function(X_test)
    best_params[name] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    results.append({
        "Model": name,
        "CV Acc": search.best_score_,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC AUC": roc_auc_score(y_test, scores),
        "Precision (macro)": precision_score(y_test, pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y_test, pred, average="macro"),
        "F1 (macro)": f1_score(y_test, pred, average="macro"),
    })

results_df = (pd.DataFrame(results)
              .sort_values("Accuracy", ascending=False)
              .reset_index(drop=True))
results_df.index += 1
results_df.index.name = "Rank"

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
print(results_df.round(4).to_string())
print("\nBest hyperparameters:")
for name, params in best_params.items():
    print(f"  {name}: {params}")
print(f"\nBest model by accuracy: {results_df.loc[1, 'Model']} ({results_df.loc[1, 'Accuracy']:.4f})")
