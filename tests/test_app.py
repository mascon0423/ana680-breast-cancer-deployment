"""Run with python -m unittest discover -s tests -v."""

import hashlib
import unittest
from pathlib import Path

from werkzeug.datastructures import MultiDict

from app import app, metadata, model
from model_config import FEATURES


ROOT = Path(__file__).resolve().parents[1]
BENIGN = dict(zip(FEATURES, map(str, [5, 1, 1, 1, 2, 1, 3, 1, 1])))
MALIGNANT = dict(zip(FEATURES, map(str, [8, 10, 10, 8, 7, 10, 9, 7, 1])))


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_home_and_health(self):
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertEqual(home.text.count('type="number"'), 9)
        self.assertIn("Educational", home.text)
        self.assertEqual(self.client.get("/health").json["status"], "ok")
        self.assertEqual(home.headers["X-Content-Type-Options"], "nosniff")

    def test_known_predictions_and_label_mapping(self):
        for inputs, expected in [(BENIGN, "Benign (2)"), (MALIGNANT, "Malignant (4)")]:
            with self.subTest(expected=expected):
                response = self.client.post("/predict", data=inputs)
                self.assertEqual(response.status_code, 200)
                self.assertIn(expected, response.text)

    def test_every_field_is_required(self):
        for name in FEATURES:
            with self.subTest(field=name):
                incomplete = {key: value for key, value in BENIGN.items() if key != name}
                response = self.client.post("/predict", data=incomplete)
                self.assertEqual(response.status_code, 400)

    def test_invalid_scores_are_rejected(self):
        for value in ["0", "11", "1.5", "NaN", "inf", "true", "-1", "1e1", "9" * 400, ""]:
            with self.subTest(value=value[:20]):
                response = self.client.post("/predict", data={**BENIGN, FEATURES[0]: value})
                self.assertEqual(response.status_code, 400)

    def test_unknown_and_duplicate_fields_are_rejected(self):
        self.assertEqual(self.client.post("/predict", data={**BENIGN, "extra": "1"}).status_code, 400)
        duplicated = MultiDict(BENIGN)
        duplicated.add(FEATURES[0], "10")
        self.assertEqual(self.client.post("/predict", data=duplicated).status_code, 400)

    def test_invalid_html_is_escaped(self):
        payload = '<script>alert("x")</script>'
        response = self.client.post("/predict", data={**BENIGN, FEATURES[0]: payload})
        self.assertEqual(response.status_code, 400)
        self.assertNotIn(payload, response.text)
        self.assertIn("&lt;script&gt;", response.text)

    def test_large_request_is_rejected(self):
        self.assertEqual(self.client.post("/predict", data={"extra": "a" * 9000}).status_code, 413)

    def test_saved_model_and_metrics_contract(self):
        self.assertEqual(metadata["algorithm"], "XGBoost")
        self.assertEqual(metadata["features"], FEATURES)
        self.assertEqual(model.n_features_in_, 9)
        self.assertEqual((metadata["training_rows"], metadata["test_rows"]), (512, 171))
        self.assertEqual(model.get_params()["n_estimators"], 100)
        self.assertEqual(model.get_params()["max_depth"], 3)
        matrix = metadata["confusion_matrix"]
        self.assertEqual(sum(map(sum, matrix)), 171)
        self.assertAlmostEqual(metadata["accuracy"], (matrix[0][0] + matrix[1][1]) / 171)
        self.assertEqual(hashlib.sha256((ROOT / "model.pkl").read_bytes()).hexdigest(), metadata["model_sha256"])
        self.assertEqual(hashlib.sha256((ROOT / "data/Breast_Cancer_Data.csv").read_bytes()).hexdigest(), metadata["dataset_sha256"])


if __name__ == "__main__":
    unittest.main()
