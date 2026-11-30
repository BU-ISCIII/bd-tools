"""Regression checks for incomplete runs and comparable ranking groups."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml_benchmark.collect_results import collect, select_top_models


class CollectionTests(unittest.TestCase):
    def test_selected_models_include_best_oversampling(self):
        table = pd.DataFrame([
            dict(hospital="all", target="mortality", target_mode="direct", main_metric="average_precision",
                 validation_rank=rank, global_index=index, oversampling=oversampling)
            for index, (rank, oversampling) in enumerate([
                (1, "none"), (2, "none"), (3, "none"), (4, "none"), (9, "smotenc")
            ])
        ])
        selected = select_top_models(table, top_n=3)
        self.assertEqual(selected.oversampling.tolist(), ["none", "none", "none", "smotenc"])
        self.assertEqual(selected.selection_type.tolist(), [
            "no_oversampling", "no_oversampling", "no_oversampling", "best_oversampling"
        ])

    def test_ranking_direction_ties_missing_and_conditional_target(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            entries = []
            specs = [
                ("all", "direct", "completed", .7, "average_precision"),
                ("all", "direct", "completed", .7, "average_precision"),
                ("all", "direct", "completed", .4, "average_precision"),
                ("RS", "direct", "completed", .2, "average_precision"),
                ("all", "direct", "failed", .99, "average_precision"),
                ("all", "direct", "missing", None, "average_precision"),
                ("all", "direct", "invalid", None, "average_precision"),
                ("all", "conditional_binary", "completed", .8, "average_precision"),
                ("all", "direct", "completed", .2, "log_loss"),
                ("all", "direct", "completed", .6, "log_loss"),
                ("all", "direct", "completed", float("nan"), "average_precision"),
            ]
            for i, (hospital, task, status, value, metric) in enumerate(specs):
                name = "job_{}".format(i)
                entries.append(dict(global_index=i, combination_name=name, hospital=hospital,
                                    target="mortality", task_type=task, model="model_{}".format(i),
                                    imputation_method="mean", drop50="no", feature_view="all", feature_set="all"))
                if status == "missing":
                    continue
                path = run / "results/jobs" / name / "summary.json"
                path.parent.mkdir(parents=True)
                payload = dict(status=status, main_metric=metric, target={"task_type": task},
                               feature_policy={"impute_numeric": "mean", "max_feature_missing_fraction": None},
                               metrics={"validation_cv": {metric: value}, "test": {metric: .95 - i * .01}})
                path.write_text("{" if status == "invalid" else json.dumps(payload))
            pd.DataFrame(entries).to_csv(run / "job_matrix.csv", index=False)
            table, reports = collect(run)
            rows = table.set_index("global_index")
            self.assertEqual(len(rows), len(specs))
            self.assertEqual(rows.loc[0, "validation_rank"], 1)
            self.assertEqual(rows.loc[1, "validation_rank"], 1)
            self.assertEqual(rows.loc[2, "validation_rank"], 3)
            self.assertEqual(rows.loc[3, "validation_rank"], 1)  # separate hospital
            self.assertTrue(pd.isna(rows.loc[4, "validation_rank"]))
            self.assertEqual(rows.loc[5, "status"], "missing")
            self.assertEqual(rows.loc[6, "status"], "invalid_summary")
            self.assertEqual(rows.loc[7, "target_mode"], "conditional_stage")
            self.assertEqual(rows.loc[7, "validation_rank"], 1)
            self.assertEqual(rows.loc[8, "validation_rank"], 1)  # lower loss wins
            self.assertEqual(rows.loc[9, "validation_rank"], 2)
            self.assertTrue(pd.isna(rows.loc[10, "validation_rank"]))
            self.assertTrue((reports / "method_rankings.csv").is_file())
            mismatch = run / "results/jobs/job_0/summary.json"
            payload = json.loads(mismatch.read_text())
            payload["feature_policy"]["impute_numeric"] = "median"
            mismatch.write_text(json.dumps(payload))
            table, _ = collect(run)
            row = table.set_index("global_index").loc[0]
            self.assertEqual(row.settings_status, "mismatch")
            self.assertTrue(pd.isna(row.validation_rank))
            self.assertEqual(row.validation_main_metric, .7)

    def test_no_completed_jobs(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            pd.DataFrame([dict(global_index=0, combination_name="missing", hospital="all", target="y",
                               task_type="binary", model="m", imputation_method="mean", drop50="no",
                               feature_view="all", feature_set="all")]).to_csv(run / "job_matrix.csv", index=False)
            table, reports = collect(run)
            self.assertTrue(table.validation_rank.isna().all())
            self.assertTrue(pd.read_csv(reports / "best_models.csv").empty)

    def test_cli_overrides_reach_job_policy(self):
        from ml_benchmark import run_benchmark
        # Use the small reusable test config so this does not depend on run artifacts.
        prepared = Path(__file__).resolve().parents[1] / "config/test_benchmark.yml"
        for method, drop, threshold in [("knn", "yes", .5), ("mean", "no", None)]:
            with patch.object(sys, "argv", ["run_benchmark", "--config", str(prepared),
                                            "--impute-numeric", method, "--drop50", drop, "--array-index", "0"]), \
                    patch.object(run_benchmark, "run_job", return_value={}) as run:
                run_benchmark.main()
                config, job = run.call_args.args
                self.assertEqual(job.feature_policy.impute_numeric, method)
                self.assertEqual(job.feature_policy.max_feature_missing_fraction, threshold)


if __name__ == "__main__":
    unittest.main()
