import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from bacthecom.tracking import TrackingSession
from bacthecom.tracking.mlflow_tracking import _experiment_name, _validate_tracking_uri


class TrackingSessionTests(unittest.TestCase):
    def test_disabled_tracking_is_a_noop(self):
        with TrackingSession({"tracking": {"enabled": False}}, "test") as session:
            session.log_params({"model": "rf"})
            session.log_metrics({"average_precision": 0.8})
            with TemporaryDirectory() as directory:
                session.log_artifacts(Path(directory))
            self.assertIsNone(session.run_id)

    def test_auto_experiment_uses_prepared_benchmark_parent(self):
        self.assertEqual(
            _experiment_name({"output_dir": "/tmp/20261215_benchmark/results", "tracking": {"experiment": "auto"}}),
            "20261215_benchmark",
        )

    def test_local_file_store_uri_is_rejected(self):
        self.assertIsNotNone(_validate_tracking_uri(None))
        self.assertIsNotNone(_validate_tracking_uri("file:./mlruns"))
        self.assertIsNotNone(_validate_tracking_uri("./mlruns"))
        self.assertIsNone(_validate_tracking_uri("sqlite:////tmp/tracking.db"))
        self.assertIsNone(_validate_tracking_uri("http://127.0.0.1:5050"))

    def test_sqlite_session_logs_context_and_metrics(self):
        try:
            import mlflow
        except ImportError:
            self.skipTest("mlflow is not installed")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "tracking.db"
            data = root / "cohort.csv"
            data.write_text("target,feature\n0,1\n1,2\n", encoding="utf-8")
            config = {
                "output_dir": str(root / "20261215_benchmark" / "results"),
                "tracking": {
                    "enabled": True,
                    "strict": True,
                    "experiment": "auto",
                    "tracking_uri": f"sqlite:///{database}",
                    "log_artifacts": False,
                },
            }
            with TrackingSession(config, "combination", params={"target": "target"}) as session:
                session.log_benchmark_context(config, output_dir=root, data_path=data)
                session.log_metrics({"validation_cv": {"average_precision": 0.75}})
                self.assertIsNotNone(session.run_id)
            client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{database}")
            experiment = client.get_experiment_by_name("20261215_benchmark")
            self.assertIsNotNone(experiment)
            runs = client.search_runs([experiment.experiment_id])
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0].data.metrics["validation_cv/average_precision"], 0.75)


if __name__ == "__main__":
    unittest.main()
