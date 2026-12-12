# Customer Churn Intelligence & Retention System

A data science project that analyzes customer churn in a telecommunications business and builds machine learning tools to estimate whether a customer is likely to leave. The project combines data preparation, exploratory analysis, SQL, classification models, visual analytics, and prediction interfaces.

## Project Overview

Customer churn occurs when a customer stops using a company's services. Identifying the customer groups and service patterns associated with churn can help a business understand where retention efforts may be needed.

This project uses the **Telco Customer Churn** dataset to:

- Clean and prepare customer data for analysis.
- Explore churn patterns across customer demographics, services, contracts, and billing.
- Organize the dataset into a relational SQL schema and run analytical queries.
- Train and evaluate classification models.
- Present churn analysis through Plotly visualizations.
- Provide customer-level churn predictions through a Streamlit application and a FastAPI endpoint.

## Dataset

The project includes the original dataset and a cleaned version.

| File | Description | Shape |
|---|---|---:|
| `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Original Telco Customer Churn data | 7,043 rows × 21 columns |
| `data/processed/Telco_Customer_Churn_Cleaned.csv` | Processed dataset used by the analysis and modeling workflows | 7,032 rows × 21 columns |

The target variable is **`Churn`**, with `Yes` indicating a customer who left and `No` indicating a customer who stayed.

The dataset contains customer demographics, tenure, subscribed services, contract and payment details, monthly charges, and total charges. It does not contain calendar-date information; customer tenure is available in months.

Original dataset source: [Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

## Project Workflow

1. **Data preparation** – inspect and clean the source data, then save the processed dataset.
2. **Exploratory Data Analysis (EDA)** – study churn distribution and relationships between churn and customer/service attributes.
3. **SQL analysis** – split the customer information into related tables and query churn metrics and segments.
4. **Machine learning** – preprocess numerical and categorical features, train classification models, and compare evaluation metrics.
5. **Visualization** – build Plotly charts and dashboard views to communicate churn patterns.
6. **Prediction** – use the trained model to estimate churn probability for a customer.

## Machine Learning

The repository contains modeling notebooks and a training script covering these classifiers:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Support Vector Machine (SVM)
- Random Forest

Additional notebooks also experiment with Random Forest.

The modeling workflows use preprocessing techniques such as numerical imputation, feature scaling, and categorical one-hot encoding. Model evaluation includes metrics such as Accuracy, Precision, Recall, F1-score, and ROC-AUC, depending on the notebook or workflow.

> Model performance depends on the selected workflow, preprocessing, and train/test split. Refer to the corresponding notebook or training output for the exact results; no single metric is presented here as the result of every model.

## Repository Structure

```text
R5_DEPI_Final_Project-main/
│
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/
│       └── Telco_Customer_Churn_Cleaned.csv
│
├── docs/
│   ├── 01-project-planning-management.md
│   ├── 02-literature-review.md
│   ├── 03-requirements-gathering.md
│   └── Project and business reports (PDF)
│
├── notebooks/
│   ├── 01_data_cleaning/
│   ├── 02_eda/
│   ├── 03_modeling/
│   └── 04_dashboard/
│
├── sql/
│   ├── 01_schema.sql
│   └── 02_analysis_queries.sql
│
├── src/
│   └── train_models_mostafa.py
│
├── streamlit_app/
│   ├── app.py
│   ├── train_model.py
│   ├── model.joblib
│   ├── meta.json
│   └── requirements.txt
│
├── api.py
├── churn_model.joblib
└── requirements.txt
```

## Getting Started

### 1. Clone the repository

```bash
git clone <REPOSITORY_URL>
cd R5_DEPI_Final_Project-main
```

Replace `<REPOSITORY_URL>` with the repository's Git URL.

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 3. Install the main project dependencies

```bash
pip install -r requirements.txt
```

For notebook-based analysis, make sure Jupyter and the libraries used by the notebooks are installed. Depending on the notebook, these may include:

```bash
pip install jupyter numpy matplotlib seaborn plotly psycopg2-binary
```

## Run the Streamlit Prediction App

The Streamlit app loads the model and feature metadata stored in `streamlit_app/`.

```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

The app provides input fields for customer information and displays the predicted churn probability, churn-risk result, and retention chance.

To retrain the Streamlit model and regenerate its metadata from the processed dataset:

```bash
python train_model.py
```

Run the training command from inside the `streamlit_app/` directory.

## Run the FastAPI Prediction Endpoint

The root-level API loads `churn_model.joblib` from the project root.

Install the root requirements, then run:

```bash
uvicorn api:app --reload
```

The API runs locally at:

```text
http://127.0.0.1:8000
```

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### Prediction endpoint

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/predict` | Returns a churn probability and a Boolean churn prediction |

The request body must include the customer features defined by the `Customer` schema in `api.py`. The endpoint returns:

```json
{
  "churn_probability": 0.72,
  "churn": true
}
```

The values above are an illustrative response format, not a measured prediction for a particular customer.

## SQL Database

The SQL scripts define a relational structure derived from the original customer dataset:

- **`customers`** – customer demographics, tenure, and churn label.
- **`services`** – phone and internet service subscriptions.
- **`contracts`** – contract type, billing method, and charges.

Run `sql/01_schema.sql` to create the tables. The script drops existing tables with these names before recreating them, so do not run it against a database containing data you need to preserve.

`sql/02_analysis_queries.sql` contains queries for overall churn, churn distribution, contract type, internet service, payment method, and technical support/security combinations.

## Notebooks and Documentation

- `notebooks/01_data_cleaning/` – data cleaning workflow.
- `notebooks/02_eda/` – exploratory analysis and SQL-related analysis.
- `notebooks/03_modeling/` – model training, tuning, and evaluation experiments.
- `notebooks/04_dashboard/` – Plotly dashboard and visualization work.
- `docs/` – project planning, literature review, requirements, and project/business reports.

Open the notebooks with Jupyter and run their cells in order. Some notebooks use relative file paths, so launch Jupyter from the repository root or adjust the paths if you open a notebook from another working directory. Database-related notebooks may also require a configured PostgreSQL connection.

## Technologies

- **Programming:** Python
- **Data processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Machine Learning:** Scikit-learn
- **Database:** SQL, PostgreSQL
- **Applications / API:** Streamlit, FastAPI, Uvicorn
- **Model persistence:** Joblib
- **Development:** Jupyter Notebook, Git, GitHub

## Notes

- The repository contains separate model artifacts for the Streamlit app and the root-level API. Each application loads its own model file.
- The root `requirements.txt` and `streamlit_app/requirements.txt` serve different execution paths; install the requirements for the application you intend to run.
- The project contains an `ELmashro3_organized/` directory with an organized copy of project materials. The paths and commands in this README refer to the repository-root folders shown in the structure above.
- Do not use the sample API response as a real model result. For actual performance, consult the saved training output and the relevant modeling notebook.

## Team

**DEPI Final Project – Customer Churn Intelligence & Retention System**

Add the team members' names, roles, and GitHub profiles here.
