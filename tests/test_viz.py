from unittest import TestCase

import matplotlib.pyplot as plt

from evaluate.visualization import radar_plot


class TestViz(TestCase):
    def test_invert_range(self):
        data = [{"accuracy": 0.9, "precision": 0.8}, {"accuracy": 0.7, "precision": 0.6}]
        model_names = ["model1", "model2"]
        wrong_invert_range = ["latency_in_seconds"]  # Value not present in data
        with self.assertRaises(ValueError):
            radar_plot(data, model_names, wrong_invert_range)

    def test_output_is_plot(self):
        data = [
            {"accuracy": 0.9, "precision": 0.8, "latency_in_seconds": 48.1},
            {"accuracy": 0.7, "precision": 0.6, "latency_in_seconds": 51.4},
        ]
        model_names = ["model1", "model2"]
        invert_range = ["latency_in_seconds"]
        out_plt = radar_plot(data, model_names, invert_range)
        self.addCleanup(plt.close, out_plt)
        self.assertIsInstance(out_plt, plt.Figure)
        legend = next(axis.get_legend() for axis in out_plt.axes if axis.get_legend() is not None)
        self.assertEqual([label.get_text() for label in legend.get_texts()], model_names)
