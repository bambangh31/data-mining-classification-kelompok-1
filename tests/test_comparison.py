import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier

from src.comparison import MODELS, make_models, predict_tabpfn, prepare_tabpfn, run, verify_full_tabpfn_train


class ComparisonTests(unittest.TestCase):
    def test_batched_prediction_keeps_order_class_and_last_partial_batch(self):
        class Predictor:
            classes_ = np.array([1, 0])

            def predict_proba(self, features):
                return np.column_stack((features[:, 0], 1 - features[:, 0]))

        features = np.linspace(0, 1, 700).reshape(-1, 1)
        np.testing.assert_array_equal(predict_tabpfn(Predictor(), features), features[:, 0])

    def test_factory_uses_four_requested_algorithms(self):
        models = make_models()
        self.assertEqual(tuple(models), MODELS)
        self.assertEqual(models["LightGBM"].__class__.__name__, "LGBMClassifier")
        self.assertEqual(models["TabPFN"].__class__.__name__, "TabPFNClassifier")
        self.assertEqual(models["LightGBM"].random_state, 42)
        self.assertIsNone(models["TabPFN"].inference_config["SUBSAMPLE_SAMPLES"])

    def test_full_train_checkpoint_is_explicit_and_does_not_bypass_limits(self):
        model = make_models(device="cuda", tabpfn_version="v3.5-fast", tabpfn_estimators=1)["TabPFN"]
        self.assertIn("v3.5-fast", str(model.model_path))
        self.assertEqual(model.n_estimators, 1)
        self.assertFalse(model.ignore_pretraining_limits)
        self.assertEqual(model.inference_config, {"SUBSAMPLE_SAMPLES": None})

    def test_full_train_audit_rejects_internal_sampling_or_missing_rows(self):
        config = SimpleNamespace(SUBSAMPLE_SAMPLES=None, MAX_NUMBER_OF_SAMPLES=1_000_000)
        processor = SimpleNamespace(subsample_row_indices=None, configs=[None, None])
        model = SimpleNamespace(get_inference_config=lambda: config, n_train_samples_=100,
                                ensemble_preprocessor_=processor)
        audit = verify_full_tabpfn_train(model, 100)
        self.assertTrue(audit["verified"])
        self.assertEqual(audit["fitted_rows"], 100)
        self.assertEqual(audit["member_row_counts"], [100, 100])
        config.SUBSAMPLE_SAMPLES = 50
        with self.assertRaisesRegex(ValueError, "subsampling internal"):
            verify_full_tabpfn_train(model, 100)
        config.SUBSAMPLE_SAMPLES = None
        model.n_train_samples_ = 50
        with self.assertRaisesRegex(ValueError, "Jumlah baris"):
            verify_full_tabpfn_train(model, 100)
        model.n_train_samples_ = 100
        processor.subsample_row_indices = [np.arange(99)]
        with self.assertRaisesRegex(ValueError, "subset"):
            verify_full_tabpfn_train(model, 100)
        processor.subsample_row_indices = [np.zeros(100, dtype=int)]
        with self.assertRaisesRegex(ValueError, "subset"):
            verify_full_tabpfn_train(model, 100)
        processor.subsample_row_indices = [np.arange(100)[::-1]]
        self.assertTrue(verify_full_tabpfn_train(model, 100)["verified"])

    def test_full_train_mode_rejects_a_subset_before_loading_data(self):
        with self.assertRaisesRegex(ValueError, "Full-train"):
            run(Path("absent"), Path("absent"), tabpfn_train_limit=500, require_full_train=True)

    def test_prediction_batch_size_does_not_allow_zero(self):
        with self.assertRaises(ValueError):
            predict_tabpfn(None, np.zeros((3, 2)), batch_size=0)

    def test_oversampling_maps_only_to_selected_original_train_rows(self):
        x, y = make_classification(n_samples=100, n_features=8, weights=[.85, .15], random_state=42)
        a, b, indices, sampler = prepare_tabpfn(x, y, train_limit=40)
        self.assertEqual(len(indices), 40)
        self.assertEqual(np.sum(b == 0), np.sum(b == 1))
        np.testing.assert_array_equal(a, x[indices[sampler.sample_indices_]])
        np.testing.assert_array_equal(b, y[indices[sampler.sample_indices_]])
        self.assertEqual(len(np.unique(indices[sampler.sample_indices_])), 40)
        repeated = prepare_tabpfn(x, y, train_limit=40)
        np.testing.assert_array_equal(a, repeated[0])

    def test_full_train_is_default_and_invalid_limits_fail(self):
        x, y = make_classification(n_samples=100, n_features=8, weights=[.8, .2], random_state=42)
        _, labels, indices, _ = prepare_tabpfn(x, y)
        np.testing.assert_array_equal(indices, np.arange(100))
        self.assertEqual(sum(labels == 0), sum(labels == 1))
        with self.assertRaises(ValueError):
            prepare_tabpfn(x, y, train_limit=3)

    def test_complete_run_and_failure_reporting_without_reading_test(self):
        x, y = make_classification(n_samples=120, n_features=8, weights=[.8, .2], random_state=42)
        with tempfile.TemporaryDirectory() as tmp:
            data, output = Path(tmp) / "data", Path(tmp) / "results"
            data.mkdir()
            for split, begin, end in [("train", 0, 90), ("validation", 90, 120)]:
                sparse.save_npz(data / f"X_{split}.npz", sparse.csr_matrix(x[begin:end]))
                pd.DataFrame({"target": y[begin:end]}).to_csv(data / f"y_{split}.csv", index=False)
                pd.DataFrame({"patient_nbr": range(begin, end)}).to_csv(data / f"ids_{split}.csv", index=False)
            (data / "metadata.json").write_text(json.dumps({"target_mode": "binary"}))
            original = (data / "X_validation.npz").read_bytes()
            models = {name: RandomForestClassifier(n_estimators=2, random_state=42) for name in MODELS}
            models["Dummy_prior"] = DummyClassifier(strategy="prior")
            with patch("src.comparison.make_models", return_value=models), patch(
                    "tabpfn.model_loading.save_fitted_tabpfn_model") as save:
                table = run(data, output, tabpfn_train_limit=40)
                save.assert_called_once()
            self.assertEqual(tuple(table.model), MODELS)
            self.assertEqual(set(table.status), {"completed"})
            experiment = json.loads((output / "experiment.json").read_text())
            self.assertEqual(experiment["status"], "completed")
            self.assertFalse(experiment["test_evaluated"])
            self.assertEqual(experiment["experiments"]["LightGBM"]["training_rows"], 90)
            self.assertEqual(experiment["oversampling"]["selected_train_rows"], 40)
            self.assertTrue(experiment["oversampling"]["train_subset_used"])
            self.assertFalse(experiment["oversampling"]["validation_resampled"])
            self.assertEqual(original, (data / "X_validation.npz").read_bytes())
            saved_indices = np.load(output / "models/tabpfn_original_train_indices.npy")
            self.assertTrue((saved_indices < 90).all())
            predictions = pd.read_csv(output / "models/validation_predictions_TabPFN.csv")
            np.testing.assert_array_equal(predictions.y_true, y[90:])
            tuned = pd.read_csv(output / "validation_threshold_metrics.csv").set_index("model")
            for row in table.itertuples():
                self.assertGreaterEqual(tuned.loc[row.model, "f1"] + 1e-12, row.f1)
            tabpfn = models["TabPFN"]
            original_fit = tabpfn.fit

            def fit_all_rows(features, labels):
                tabpfn.n_train_samples_ = len(labels)
                tabpfn.ensemble_preprocessor_ = SimpleNamespace(subsample_row_indices=None, configs=[None])
                return original_fit(features, labels)

            tabpfn.get_inference_config = lambda: SimpleNamespace(
                SUBSAMPLE_SAMPLES=None, MAX_NUMBER_OF_SAMPLES=1_000_000)
            with patch("src.comparison.make_models", return_value=models), patch.object(
                    tabpfn, "fit", side_effect=fit_all_rows), patch(
                    "tabpfn.model_loading.save_fitted_tabpfn_model"):
                full_table = run(data, output / "full", tabpfn_train_limit=None,
                                 tabpfn_version="v3.5-fast", tabpfn_estimators=1,
                                 tabpfn_prediction_batch_size=7, require_full_train=True)
            self.assertEqual(set(full_table.status), {"completed"})
            full = json.loads((output / "full/experiment.json").read_text())
            self.assertTrue(full["tabpfn_full_train_required"])
            self.assertFalse(full["oversampling"]["train_subset_used"])
            self.assertEqual(full["oversampling"]["selected_train_rows"], 90)
            self.assertEqual(full["tabpfn_prediction_batch_size"], 7)
            self.assertEqual(full["tabpfn_estimators"], 1)
            audit = full["experiments"]["TabPFN"]["full_train_audit"]
            self.assertTrue(audit["verified"])
            self.assertEqual(audit["fitted_rows"], 2 * np.bincount(y[:90]).max())
            full_indices = np.load(output / "full/models/tabpfn_original_train_indices.npy")
            np.testing.assert_array_equal(np.unique(full_indices), np.arange(90))
            self.assertEqual(original, (data / "X_validation.npz").read_bytes())
            with patch("src.comparison.make_models", return_value=models), patch.object(
                    models["TabPFN"], "fit", side_effect=RuntimeError("checkpoint unavailable")):
                failed = run(data, output / "failure")
            self.assertEqual(failed.set_index("model").loc["TabPFN", "status"], "failed")
            self.assertTrue(pd.isna(failed.set_index("model").loc["TabPFN", "roc_auc"]))
            failure = json.loads((output / "failure/experiment.json").read_text())
            self.assertEqual(failure["status"], "incomplete")
            with self.assertRaises(FileExistsError):
                run(data, output)


if __name__ == "__main__":
    unittest.main()
