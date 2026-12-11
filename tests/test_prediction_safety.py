import unittest
from unittest.mock import MagicMock, patch

from backend.services import xray_service


class PredictionSafetyTests(unittest.TestCase):
    def test_suppressed_primary_label_does_not_save_diagnosis_or_score(self):
        fake_xray = MagicMock()
        fake_xray.id = 123
        fake_xray.predicted_label = None
        fake_xray.predicted_probability = None
        fake_xray.triage_level = None
        fake_xray.model_name = None
        fake_xray.prediction_json = None
        fake_xray.processing_status = None

        fake_db = MagicMock()
        predictions = [
            {
                "label": "Cardiomegaly",
                "probability": 0.99,
                "finding": "not_calibrated",
                "calibration_status": "not_calibrated",
            },
            {
                "label": "Pleural Effusion",
                "probability": 0.95,
                "finding": "not_calibrated",
                "calibration_status": "not_calibrated",
            },
        ]

        with patch.object(
            xray_service,
            "get_xray_by_id",
            return_value=fake_xray,
        ):
            with patch.object(fake_db, "commit") as commit:
                with patch.object(fake_db, "refresh") as refresh:
                    result = xray_service.save_prediction_result(
                        db=fake_db,
                        xray_id=123,
                        predictions=predictions,
                        model_name="Three-Model Weighted Ensemble",
                        suppress_primary_label=True,
                    )

        self.assertIs(result, fake_xray)
        self.assertEqual(
            fake_xray.predicted_label,
            "Pending clinician review",
        )
        self.assertIsNone(fake_xray.predicted_probability)
        self.assertEqual(
            fake_xray.triage_level,
            "Pending clinician review",
        )
        self.assertEqual(
            fake_xray.model_name,
            "Three-Model Weighted Ensemble",
        )
        self.assertEqual(
            fake_xray.processing_status,
            "analyzed",
        )
        self.assertEqual(
            __import__("json").loads(fake_xray.prediction_json),
            predictions,
        )

        commit.assert_called_once()
        refresh.assert_called_once_with(fake_xray)

    def test_empty_predictions_are_rejected_without_commit(self):
        fake_db = MagicMock()

        with patch.object(
            xray_service,
            "get_xray_by_id",
            return_value=MagicMock(),
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Prediction results are empty",
            ):
                xray_service.save_prediction_result(
                    db=fake_db,
                    xray_id=123,
                    predictions=[],
                    model_name="Test",
                    suppress_primary_label=True,
                )

        fake_db.commit.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
