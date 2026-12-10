"""Dashboard regression tests. Run with python -m unittest test_app."""
import base64
import json
import unittest
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from core import BOUNDS, Optimizer, fitness, initial


def plot_array(data):
    if isinstance(data, list):
        return np.asarray(data)
    values = np.frombuffer(base64.b64decode(data["bdata"]), dtype=data["dtype"])
    if "shape" in data:
        return values.reshape(tuple(map(int, data["shape"].split(","))))
    return values


class Dashboard(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30).run()
        self.check_page()

    def check_page(self):
        self.assertFalse(list(self.app.exception))
        charts = self.app.get("plotly_chart")
        self.assertEqual(len({p.proto.id for p in charts}), len(charts))

    def test_controls_and_benchmarks(self):
        for name in BOUNDS:
            self.app.selectbox[0].set_value(name).run()
            opts = self.app.session_state["opts"]
            np.testing.assert_array_equal(opts[0].x, opts[1].x)
            self.assertEqual(opts[0].t, 0)
            self.app.button[2].click().run()
            for opt in self.app.session_state["opts"]:
                ref = Optimizer(opt.algorithm, name, initial(name, 20, 2, 42), 50, 10042)
                ref.step()
                np.testing.assert_array_equal(opt.x, ref.x)
                self.assertEqual(opt.score, ref.score)
            before = [(opt.x.copy(), opt.best.copy(), list(opt.history)) for opt in opts]
            self.app.main.radio[0].set_value("3D Surface View").run()
            self.check_page()
            for opt, chart, (points, best, history) in zip(
                    self.app.session_state["opts"], self.app.get("plotly_chart"), before):
                surface, population, optimum, leader = json.loads(chart.proto.spec)["data"]
                self.assertEqual(surface["type"], "surface")
                grid = np.stack(np.meshgrid(plot_array(surface["x"]), plot_array(surface["y"])), axis=-1)
                np.testing.assert_allclose(plot_array(surface["z"]), fitness(grid, name))
                np.testing.assert_array_equal(plot_array(population["x"]), points[:, 0])
                np.testing.assert_array_equal(plot_array(population["y"]), points[:, 1])
                np.testing.assert_allclose(plot_array(population["z"]), fitness(points, name))
                np.testing.assert_allclose(plot_array(leader["z"]), fitness(best, name))
                self.assertEqual(plot_array(optimum["z"])[0], 0)
                self.assertEqual(opt.history, history)
            self.app.main.radio[0].set_value("2D Contour View").run()
            for opt, (points, best, history) in zip(self.app.session_state["opts"], before):
                np.testing.assert_array_equal(opt.x, points)
                np.testing.assert_array_equal(opt.best, best)
                self.assertEqual(opt.history, history)
            self.app.button[3].click().run()
            self.assertEqual(self.app.session_state["opts"][0].t, 0)
            self.check_page()

    def test_config_change_during_run(self):
        self.app.button[0].click().run()
        self.assertTrue(self.app.session_state["running"])
        self.app.main.radio[0].set_value("3D Surface View").run()
        self.assertTrue(self.app.session_state["running"])
        self.assertTrue(all(opt.t == 0 for opt in self.app.session_state["opts"]))
        self.app.number_input[0].set_value(7).run()
        self.assertFalse(self.app.session_state["running"])
        for opt in self.app.session_state["opts"]:
            self.assertEqual(opt.t, 0)
            np.testing.assert_array_equal(opt.x, initial("Sphere", 20, 2, 7))
        self.check_page()

    def test_comparisons_and_theory(self):
        self.app.sidebar.radio[0].set_value("Comparative analysis").run()
        for name in BOUNDS:
            self.app.selectbox[0].set_value(name).run()
            for dim in (10, 30, 50):
                self.app.selectbox[1].set_value(dim).run()
                for view, count in [("Individual algorithm views", 5), ("Combined comparison", 3)]:
                    self.app.main.radio[0].set_value(view).run()
                    self.check_page()
                    self.assertEqual(len(self.app.get("plotly_chart")), count)
        self.assertEqual(len(self.app.get("download_button")), 2)
        self.app.sidebar.radio[0].set_value("Algorithm theory").run()
        self.check_page()
        self.assertEqual(len(self.app.expander), 5)


if __name__ == "__main__":
    unittest.main()
