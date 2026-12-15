from unittest import TestCase

import matplotlib.pyplot as plt
import numpy as np

from evaluate.visualization import radar_plot


class TestViz(TestCase):
    def test_invert_range(self):
        data = [{"accuracy": 0.9, "precision": 0.8}, {"accuracy": 0.7, "precision": 0.6}]
        model_names = ["model1", "model2"]
        wrong_invert_range = ["latency_in_seconds"]  # Value not present in data
        with self.assertRaises(ValueError):
            radar_plot(data, model_names, wrong_invert_range)

    def test_tied_first_metric_preserves_other_differences(self):
        data = [{"accuracy": 0.8, "loss": 1.0}, {"accuracy": 0.8, "loss": 2.0}]
        fig = radar_plot(data, ["a", "b"], invert_range=["loss"])
        self.addCleanup(plt.close, fig)
        first, second = fig.axes[1].lines
        self.assertGreater(first.get_ydata()[1], second.get_ydata()[1])

    def test_tied_zero_metric_has_finite_midpoint(self):
        data = [{"accuracy": 0.7, "errors": 0}, {"accuracy": 0.9, "errors": 0}]
        fig = radar_plot(data, ["a", "b"], invert_range=["errors"])
        self.addCleanup(plt.close, fig)
        midpoint = np.mean(fig.axes[1].get_ylim())
        for line in fig.axes[1].lines:
            self.assertAlmostEqual(line.get_ydata()[1], midpoint)

    def test_single_model_has_finite_coordinates(self):
        fig = radar_plot([{"accuracy": 0.9, "loss": 0.2}], ["only"])
        self.addCleanup(plt.close, fig)
        self.assertTrue(np.isfinite(fig.axes[1].lines[0].get_ydata()).all())

    def test_output_is_plot(self):
        data = [
            {"accuracy": 0.9, "precision": 0.8, "latency_in_seconds": 48.1},
            {"accuracy": 0.7, "precision": 0.6, "latency_in_seconds": 51.4},
        ]
        model_names = ["model1", "model2"]
        invert_range = ["latency_in_seconds"]
        out_plt = radar_plot(data, model_names, invert_range)
        self.assertIsInstance(out_plt, plt.Figure)
