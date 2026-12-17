# ANA 680: Breast Cancer Model Deployment

[Open the live Flask application](https://ana680-breast-cancer-mascon0423-wgbf.onrender.com) · [GitHub Actions](https://github.com/mascon0423/ana680-breast-cancer-deployment/actions)

This project retrains XGBoost, the most accurate classifier from Assignment 1,
and saves it as `model.pkl`. Flask loads the saved model and serves predictions
through a web form. GitHub Actions tests each change to `main`. Render hosts
the application and is configured to deploy updates after those checks pass.

[Submission links](SUBMISSION.txt) · [Live health check](https://ana680-breast-cancer-mascon0423-wgbf.onrender.com/health)

## Model selection and data

XGBoost had the highest Assignment 1 holdout accuracy: **97.08%**, compared with
96.49% for RBF SVM and 95.32%–95.91% for the other classifiers. This project
retains the winning XGBoost settings: 100 estimators, maximum depth 3, learning
rate 0.1, a binary logistic objective, and random seed 42.

The public UCI Breast Cancer Wisconsin (Original) data is included at
`data/Breast_Cancer_Data.csv`. It has 699 raw records. Removing the 16 rows with
missing values leaves 683 complete records. The sample ID is excluded, leaving
nine cytology predictors scored from 1 to 10. The same stratified 75/25 split
as Assignment 1 gives 512 training and 171 test records. The saved classifier
is fitted on those 512 training records; its held-out confusion matrix is:

```text
                    Predicted benign   Predicted malignant
Actual benign              106                  5
Actual malignant             0                 60
```

XGBoost is trained with labels 0/1. The form maps them back to the dataset's
benign (2) and malignant (4) labels. No augmentation or hyperparameter search
is added because this assignment deploys the model selected in the earlier
comparison. These results describe this historical row-level holdout;
repeated sample codes and duplicate records were retained as in Assignment 1.

## Files required by the assignment

- `train_model.py`: retrains the selected classifier and saves the pickle.
- `model.pkl` and `model_metadata.json`: trained model, input order, checksums,
  package versions, and evaluation results.
- `app.py` and `model_config.py`: Flask routes, input validation, and class labels.
- `templates/index.html` and `static/style.css`: accessible nine-input form.
- `.github/workflows/deploy.yaml`: GitHub Actions checks required for deployment.
- `render.yaml`: free web service, build, start, health check and deployment trigger.
- `Procfile`: portable copy of the Gunicorn command in `render.yaml`.
- `requirements.txt` and `.python-version`: pinned dependencies and Python 3.12.
- `tests/test_app.py`: runnable model and application contract checks.

## Local setup and PyCharm

Use Python 3.12, which is supported by Render and by the pinned ML packages:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python app.py
```

Open http://127.0.0.1:5000 and enter integer scores from 1 to 10. On Windows,
use `.venv\Scripts\python.exe` in place of `.venv/bin/python`. On macOS, XGBoost
requires the OpenMP runtime; it is already available on the development computer.

The ANA680 PyCharm project has an `assignment 3` folder and a matching run
configuration that uses this assignment's isolated Python 3.12 environment.
The virtual environment is intentionally excluded from Git.

To retrain, run `.venv/bin/python train_model.py`, rerun the tests, and commit
both `model.pkl` and `model_metadata.json` with the code changes. The application
loads the saved model at startup; it does not retrain on each request. Pickle
files must come only from this trusted training code, never from a user upload
or an untrusted download. The app checks the model checksum before loading it.

## Why Render meets the assignment requirements

I chose Render because its free Python service runs the Flask form, saved
XGBoost model and Gunicorn server together. It also supports automatic
deployments after GitHub Actions passes. A public HTTPS address lets the
instructor test predictions without installing Python. The free service sleeps
after 15 minutes of inactivity. Allow about a minute for the first request.

## Continuous integration and deployment

1. GitHub Actions installs the pinned packages on Linux and runs eight tests on
   pull requests and pushes to `main`. The tests check model integrity, class
   labels, valid predictions, invalid inputs and the health endpoint.
2. Render's **After CI Checks Pass** setting (`autoDeployTrigger: checksPass`)
   gates new deployments on the GitHub checks for the linked branch. Pull
   requests run tests without changing the production app. Render handles CD
   directly, so GitHub Actions needs no hosting credentials.
3. Render installs the dependencies and repeats the tests during the build,
   including the initial deployment. Gunicorn starts one worker on Render's
   assigned port. Render checks `/health` before routing traffic to the release.

To reproduce the deployment, [connect GitHub to Render](https://render.com/docs/git-provider)
and grant the Render GitHub App access to this repository so it can receive
pushes and CI results. In Render, choose **New → Blueprint**, select `main`
and use the root `render.yaml`. Review the
plan for one free web service before applying it. For a separate installation,
choose a unique service name. The Blueprint sets the start command directly.
Linux uses `xgboost-cpu` to avoid installing GPU libraries.

## Verify the deployed model

Visit the public URL, then enter these scores in form order and submit.

| Input scores | Expected result |
| --- | --- |
| 5, 1, 1, 1, 2, 1, 3, 1, 1 | Benign (2) |
| 8, 10, 10, 8, 7, 10, 9, 7, 1 | Malignant (4) |

Append `/health` to the URL to check for status `ok` and model `XGBoost`.
Compare the deployed commit in Render Events with the successful GitHub Actions
run. If a release fails, inspect the build and runtime logs. Revert the faulty
commit on GitHub and let the corrected version pass CI and redeploy.

## Educational use

The form uses the original dataset's cytology scoring system. It returns a
model classification for course demonstration, not a medical diagnosis. Input
values are validated on the server; invalid, missing, duplicate, or extra
fields are rejected. The service does not retain submitted measurements.

## Dataset attribution and deployment references

Wolberg, W. (1990). *Breast Cancer Wisconsin (Original)* [Data set].
UCI Machine Learning Repository. https://doi.org/10.24432/C5HP4Z
Dataset license: CC BY 4.0, as listed by UCI.

- https://render.com/docs/deploy-flask
- https://render.com/docs/blueprint-spec
- https://render.com/docs/deploys
- https://render.com/docs/free
- https://docs.github.com/en/actions
