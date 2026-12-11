import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from fastapi.testclient import TestClient

from backend.main import app
from backend.db.database import engine
import backend.api.ensemble as ensemble
from backend.ml.labels import CHEXPERT_LABELS


class TestUser:
    id = 999
    email = "ensemble-test@example.invalid"
    full_name = "Ensemble Test User"


class FakeModel:
    def __call__(self, image):
        # Synthetic logits: this is not real model inference.
        return torch.zeros((1, 14))


class TestEnsembleAPISafety(unittest.TestCase):

    def test_prediction_response_safety(self):
        original_functions = {
            name: getattr(ensemble, name)
            for name in (
                "load_ensemble",
                "preprocess_image",
                "get_xray_by_id",
                "save_prediction_result",
            )
        }
        original_overrides = app.dependency_overrides.copy()

        try:
            ensemble.load_ensemble = lambda: (
                {
                    "resnet50": FakeModel(),
                    "densenet121": FakeModel(),
                    "efficientnet_b0": FakeModel(),
                },
                {},
            )

            ensemble.preprocess_image = lambda path: torch.zeros(
                (1, 3, 224, 224)
            )

            with tempfile.TemporaryDirectory() as tmp:
                image_path = Path(tmp) / "placeholder.png"
                image_path.touch()

                fake_xray = SimpleNamespace(
                    id=123,
                    patient_id=456,
                    file_path=str(image_path),
                )

                ensemble.get_xray_by_id = (
                    lambda db, xray_id: fake_xray
                )

                saved_record = SimpleNamespace(
                    id=123,
                    patient_id=456,
                    triage_level="Pending clinician review",
                )

                def fake_save(**kwargs):
                    self.assertTrue(
                        kwargs["suppress_primary_label"]
                    )
                    return saved_record

                ensemble.save_prediction_result = fake_save

                app.dependency_overrides[
                    ensemble.get_current_user
                ] = lambda: TestUser()

                app.dependency_overrides[
                    ensemble.get_db
                ] = lambda: object()

                with TestClient(app) as client:
                    response = client.post(
                        "/ensemble/xrays/123/predict"
                    )

                self.assertEqual(response.status_code, 200)
                data = response.json()
                predictions = data["predictions"]

                self.assertEqual(len(predictions), 14)
                self.assertEqual(
                    {p["label"] for p in predictions},
                    set(CHEXPERT_LABELS),
                )

                self.assertIsNone(data["highest_probability"])
                self.assertEqual(
                    data["primary_finding_status"],
                    "pending_clinician_review",
                )

                diseases = [
                    p for p in predictions
                    if p["label"] != "No Finding"
                ]
                self.assertEqual(len(diseases), 13)

                for item in diseases:
                    with self.subTest(label=item["label"]):
                        self.assertEqual(
                            item["finding"], "not_calibrated"
                        )
                        self.assertEqual(
                            item["calibration_status"],
                            "not_calibrated",
                        )
                        self.assertIsNone(item["threshold"])

                no_finding = next(
                    p for p in predictions
                    if p["label"] == "No Finding"
                )
                self.assertEqual(
                    no_finding["finding"],
                    "reference_score_only",
                )
                self.assertIsNone(no_finding["threshold"])

                self.assertIn(
                    "Research prototype only", data["note"]
                )
                self.assertIn(
                    "must not be used to diagnose", data["note"]
                )
                self.assertEqual(
                    data["triage_level"],
                    "Pending clinician review",
                )

        finally:
            for name, original in original_functions.items():
                setattr(ensemble, name, original)

            app.dependency_overrides.clear()
            app.dependency_overrides.update(original_overrides)
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
