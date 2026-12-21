"""Synthetic data only. Run from the project root with python -m unittest discover -s tests."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import laspy
import numpy as np

import real_data_loader as loader
from evaluator import compute_summary, evaluate_single


def write_scan(path, points):
    cloud = laspy.create()
    cloud.header.scales = np.full(3, 0.0001)
    cloud.x, cloud.y, cloud.z = points.T
    cloud.write(path)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.scene = Path(directory.name)
        self.gt = self.scene / "3-GroundTruth" / "1-2"
        self.gt.mkdir(parents=True)
        self.pose = np.array([[0, -1, 0, 4], [1, 0, 0, 2], [0, 0, 1, 1], [0, 0, 0, 1.]])
        np.savetxt(self.gt / "transformation.txt", self.pose)
        self.points = np.random.default_rng(8).normal(size=(150, 3)).round(4) + [2, 4, 5]

    def test_normalization_preserves_source_to_target(self):
        raw = self.scene / "1-RawPointCloud"
        raw.mkdir()
        write_scan(raw / "1.las", self.points)
        write_scan(raw / "2.las", self.points @ self.pose[:3, :3].T + self.pose[:3, 3])
        for rotation in (0., 30.):
            with self.subTest(rotation=rotation):
                src, tgt, pose = loader.create_real_experiment_pair(
                    self.scene, voxel_size=0, rotation_deg=rotation
                )
                projected = np.asarray(src.points) @ pose[:3, :3].T + pose[:3, 3]
                np.testing.assert_allclose(projected, np.asarray(tgt.points), atol=1e-10)

    def test_aligned_pair_uses_identity(self):
        aligned = self.scene / "2-AlignedPointCloud"
        aligned.mkdir()
        for i in (1, 2):
            write_scan(aligned / f"{i}.laz", self.points)
        _, _, pose = loader.create_real_experiment_pair(self.scene, use_raw=False)
        np.testing.assert_allclose(pose, np.eye(4), atol=1e-12)

    def test_invalid_retention_rejected_before_io(self):
        for value in (-0.1, 0, 1.1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                loader.create_real_experiment_pair(self.scene, overlap_ratio=value)

    def test_baseline_cli_writes_only_requested_plots(self):
        raw = self.scene / "1-RawPointCloud"
        raw.mkdir()
        for i in (1, 2):
            write_scan(raw / f"{i}.las", self.points)
        np.savetxt(self.gt / "transformation.txt", np.eye(4))
        script = Path(__file__).resolve().parents[1] / "main.py"
        result = subprocess.run(
            [sys.executable, str(script), "--scene", str(self.scene),
             "--trials", "1", "--experiments", "A"],
            cwd=self.scene, capture_output=True, text=True, timeout=90,
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        pngs = {p.name for p in self.scene.glob("*.png") if p.stat().st_size}
        self.assertEqual(pngs, {"result_A_baseline.png", "icp_registration_result.png",
                                "lp-icp_registration_result.png"})

    def test_reverse_ground_truth(self):
        np.testing.assert_allclose(loader.load_gt_matrix(self.scene, 2, 1) @ self.pose, np.eye(4))

    def test_speed_uses_each_point_limit_and_preserves_config(self):
        import main
        original = main.REAL_DATA_CONFIG.copy()
        limits = []

        def collect(**kwargs):
            limits.append(kwargs["max_points"])
            return None, None, np.eye(4)

        result = dict(T_pred=np.eye(4), time=0.1, fitness=1., inlier_rmse=0.)
        with (patch.object(main, "N_TRIALS", 1),
              patch.object(loader, "create_real_experiment_pair", side_effect=collect),
              patch.object(main, "run_icp", return_value=result),
              patch.object(main, "run_lp_icp", return_value=result),
              patch.object(main, "plot_speed_comparison")):
            main.experiment_E_speed()
        self.assertEqual(limits, [2000, 5000, 10000, 20000, 30000])
        self.assertEqual(main.REAL_DATA_CONFIG, original)

    def test_recall_requires_both_errors_below_threshold(self):
        result = evaluate_single(np.eye(4), self.pose)
        self.assertAlmostEqual(result["RE"], 90.)
        self.assertAlmostEqual(result["TE"], np.sqrt(21))
        trials = [dict(RE=re, TE=te, time=1.) for re, te in [(1., .01), (15., 0.), (0., .1)]]
        self.assertAlmostEqual(compute_summary(trials, 15., .1)["RR"], 100 / 3)


if __name__ == "__main__":
    unittest.main()
