# Testing — Team 57 Student Grade Predictor

## 1. Objective

Check that the saved machine learning pipeline accepts the expected inputs, returns finite predictions, handles different student profiles and can be used for a repeatable live demonstration.

## 2. Model evaluation

The following metrics were reported on the original project's 130 held-out test records:

| Metric | Result |
| --- | ---: |
| RMSE | 1.161784 |
| MAE | 0.745980 |
| R² | 0.861589 |

Linear Regression was selected because its test RMSE was lower than that of KNN and Decision Tree Regression. These are original project evaluation results, not measurements from the browser smoke tests.

## 3. Saved pipeline checks

The fitted `model.joblib` in the Team57_Compact_Deploy.zip deployment package was loaded and tested locally with scikit-learn 1.8.0, pandas 2.2.3, NumPy 2.3.5, SciPy 1.17.0 and joblib 1.5.3. These versions match the package's requirements file.

| Test | Result |
| --- | --- |
| Deserialize the saved pipeline | Pass |
| Check that the pipeline contains preprocessing and Linear Regression | Pass |
| Verify the names and order of all nine features | Pass |
| Predict for different numerical and categorical inputs | Pass |
| Repeat the same input and verify the same prediction | Pass |
| Predict for minimum and maximum grade inputs | Pass (finite outputs; see range limitation below) |

### Test inputs

The profiles below are synthetic examples, not actual student records. The grade trend is calculated as G2 − G1.

| Case | G1 | G2 | Study time | Absences | Failures | School | Sex | Address | Trend | Model output |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| A — Higher grades | 16 | 17 | 3 | 2 | 0 | GP | F | U | +1 | 17.67 |
| B — Lower grades | 8 | 7 | 1 | 10 | 2 | GP | F | U | -1 | 7.37 |
| C — Default profile | 12 | 13 | 2 | 2 | 0 | GP | F | U | +1 | 13.46 |
| D — Lower boundary | 0 | 0 | 1 | 32 | 3 | MS | M | R | 0 | -0.31 |
| E — Upper boundary | 20 | 20 | 4 | 0 | 0 | GP | F | U | 0 | 20.99 |
| F — Other categories | 12 | 13 | 2 | 2 | 0 | MS | M | R | +1 | 12.94 |
| G — Repeat case A | 16 | 17 | 3 | 2 | 0 | GP | F | U | +1 | 17.67 |

Study time categories: 1 = less than 2 hours, 2 = 2–5 hours, 3 = 5–10 hours, 4 = more than 10 hours per week.

Case A returns a higher estimated grade than case B. Repeating case A produces the same prediction.

**Range limitation:** Cases D and E produce raw predictions outside the 0–20 grade scale. This is a known limitation of unbounded Linear Regression. The application is designed to display the raw number and an out-of-range warning rather than silently clipping it.

## 4. Browser smoke tests

Run the following checks on the live Streamlit deployment before the presentation. The deployment itself was not exercised by the local pipeline tests above. Mark each checkbox only after verifying the behavior.

- [ ] Open the public application link in an incognito browser without logging in.
- [ ] Confirm that the title, student inputs and Predict button are visible.
- [ ] Enter case A; verify that the displayed prediction is approximately 17.67.
- [ ] Enter case B; verify that the displayed prediction is approximately 7.37.
- [ ] Repeat case A; verify that the result remains approximately 17.67.
- [ ] Enter cases D and E; verify that the raw output appears with an out-of-range warning.
- [ ] Check that the application works on a mobile device.
- [ ] Run the local backup using `python -m streamlit run app.py`.

### Browser verification record

| Check | Observation |
| --- | --- |
| Test date | To be recorded |
| Tested by | To be recorded |
| Public URL | To be recorded |
| Actual prediction A | To be recorded |
| Actual prediction B | To be recorded |
| Browser/mobile issues | To be recorded |

## 5. Conclusion

The archived fitted model loaded successfully and returned finite, repeatable predictions. The test cases also demonstrate its range limitation. Browser checks remain necessary to confirm that the live app uses the same model and displays the results correctly.
