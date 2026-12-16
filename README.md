# Team 57 — Student Grade Predictor

A machine learning web application that predicts a student's final Portuguese course grade (G3) from previous grades, study habits and other student information.

Developed for the Introduction to Machine Learning course at KBTU.

## Team members

- Akbota Nurkassymova
- Yerassyl Kulseitov
- Nursultan Ayaganov

## Dataset

We used the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance), specifically the Portuguese language course data (`student-por.csv`). It contains 649 records from two Portuguese schools.

The target variable is G3, the final grade on a 0–20 scale. This is a regression task.

## Input features

| Feature | Description |
| --- | --- |
| G1 | First-period grade (0–20) |
| G2 | Second-period grade (0–20) |
| studytime | Weekly study time category (1–4) |
| absences | Number of school absences (0–32 in the app) |
| failures | Number of past class failures (0–3) |
| school | School: GP or MS |
| sex | Sex: F or M |
| address | Urban (U) or rural (R) home address |
| grade_trend | G2 − G1, calculated automatically |

Users enter eight features; the application calculates the ninth feature automatically.

## Machine learning approach

We compared Linear Regression, K-Nearest Neighbors Regression and Decision Tree Regression using an 80/20 train-test split (519 training and 130 test records) and five-fold cross-validation on the training data.

The preprocessing pipeline applies:

- Median imputation and StandardScaler to numerical features.
- Most-frequent imputation and OneHotEncoder to categorical features.
- A fitted ColumnTransformer to combine both preprocessing branches.

Linear Regression achieved the lowest test RMSE among the three models and was selected for deployment.

### Model comparison

| Model | Test RMSE (grade points) |
| --- | ---: |
| Linear Regression | **1.16** |
| KNN (k = 7) | 1.41 |
| Decision Tree (max depth = 3) | 1.39 |

### Selected model performance

| Metric | Held-out test result |
| --- | ---: |
| RMSE | 1.161784 |
| MAE | 0.745980 |
| R² | 0.861589 |

The mean absolute error is approximately 0.75 grade points. R² is a regression performance measure, not classification accuracy.

## How the application works

1. Enter the student's information in the Streamlit form.
2. Click **Predict**.
3. The app constructs a single-row DataFrame and calculates grade_trend.
4. The saved scikit-learn pipeline preprocesses the inputs and predicts G3.
5. The app displays the predicted grade and model evaluation metrics.

The fitted pipeline is stored in `model.joblib` and loaded using joblib. The model does not retrain when the user opens the app or requests a prediction.

## Run locally

Clone the repository:

```bash
git clone https://github.com/yerassyl667/Team57-Grade-Predictor.git
cd Team57-Grade-Predictor
```

Install the dependencies and start the application:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 in a browser.

Keep the dependency versions compatible with the saved model. The repository contains the fitted pipeline; the original dataset is not required for inference.

## Deployment

The application is deployed using Streamlit Community Cloud. It uses the repository's main branch, with `app.py` as the entry point.

## Repository structure

```text
Team57-Grade-Predictor/
├── .devcontainer/
├── .streamlit/
│   └── config.toml
├── app.py
├── model.joblib
├── requirements.txt
├── README.md
└── TESTING.md
```

- `app.py`: Streamlit interface and prediction logic.
- `model.joblib`: fitted preprocessing and Linear Regression pipeline.
- `requirements.txt`: Python dependencies.
- `.streamlit/config.toml`: app appearance settings.
- `TESTING.md`: model checks and application testing procedure.

## Limitations

The model was trained on historical records from two Portuguese schools, so its performance may differ on other student populations. Previous grades are strongly associated with the final grade, but sudden changes in performance may be difficult to predict.

Linear Regression is not bounded to the 0–20 grade scale. The app retains the raw prediction and warns when it is outside that range.

The result is an educational estimate, not an official grade or a substitute for academic judgment.
