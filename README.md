# ANA 680: Breast Cancer Model Deployment

This assignment retrains the best classifier from Assignment 1, saves it as
`model.pkl`, and serves predictions through a Flask form. GitHub Actions tests
the versioned model and application before deploying to the configured Heroku
app. The two addresses requested for submission are recorded in `SUBMISSION.txt`
after their existence and deployment status are verified.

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
- `.github/workflows/deploy.yaml`: tests and Heroku deployment workflow.
- `Procfile`: production Gunicorn process.
- `requirements.txt` and `.python-version`: pinned dependencies and Python 3.12.
- `tests/test_app.py`: runnable model and application contract checks.

## Local setup and PyCharm

Use Python 3.12, which is supported by Heroku and by the pinned ML packages:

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

## GitHub Actions and Heroku

The workflow runs the tests on pushes and pull requests to `main`. Deployment
requires a successful test job and a trusted `main` push or manual workflow run.
Pull requests cannot run the deployment job. The official actions are pinned
to immutable commit SHAs and the Heroku CLI version is pinned.

Configure these repository Actions settings after connecting the intended
Heroku app:

- Variable `HEROKU_APP_NAME`: the actual existing Heroku app name.
- Secret `HEROKU_API_KEY`: a Heroku deployment authorization. Keep it in GitHub
  Actions secrets; do not put it in code, this README, or a submission document.
  Ordinary Heroku OAuth authorizations are not restricted to one app; use an
  expiring dedicated authorization and revoke it after the course if appropriate.

When the app variable is unset, deployment is skipped while tests still run.
After configuring it, run the workflow manually or push the next tested commit.
The deploy job uses the official CLI to push `HEAD:main` to Heroku, then checks
`/health` and a known prediction. GitHub secrets are passed through environment
variables and are never printed by the workflow.

This application targets a standard Heroku Cedar app using `heroku/python`.
Use the repository root as the app root so Heroku finds `Procfile`,
`requirements.txt`, and `.python-version`. A suitable Heroku account and dyno
plan or student credits are required; this project does not subscribe to a paid
plan or change an account's billing configuration automatically.

Linux (Heroku and GitHub Actions) installs the official `xgboost-cpu` 3.2.0
package to avoid unnecessary GPU libraries. Other platforms install `xgboost`
3.2.0. Both provide the `xgboost` module. The Linux CI job checks that the saved
pickle loads and produces the expected classifications in that environment.

The deployment uses scikit-learn 1.5.2 to address the advisory affecting the
older 1.4.2 package used for Assignment 1. The XGBoost settings and dataset split
are retained, and the model is regenerated with the deployment dependencies.

For an unsuccessful release, inspect the Actions job and Heroku application
logs. Restore the last working Heroku release with `heroku releases:rollback
--app APP_NAME`, then correct the code and redeploy through the tested workflow.
No database migrations or persistent patient records are part of this app.

## Educational use

The form uses the original dataset's cytology scoring system. It returns a
model classification for course demonstration, not a medical diagnosis. Input
values are validated on the server; invalid, missing, duplicate, or extra
fields are rejected. The service does not retain submitted measurements.

## Dataset attribution and deployment references

Wolberg, W. (1990). *Breast Cancer Wisconsin (Original)* [Data set].
UCI Machine Learning Repository. https://doi.org/10.24432/C5HP4Z
Dataset license: CC BY 4.0, as listed by UCI.

- https://devcenter.heroku.com/articles/python-support
- https://devcenter.heroku.com/articles/python-gunicorn
- https://devcenter.heroku.com/articles/git
- https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/use-secrets
