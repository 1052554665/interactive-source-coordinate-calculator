import sys
import unittest
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APP_PATH = ROOT / "source_coordinate_calculator.py"


class CalculatorAppTests(unittest.TestCase):
    def test_default_page_loads_scene_and_exports(self):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

        self.assertFalse(at.exception)
        self.assertEqual(at.title[0].value, "128-channel microphone array")
        self.assertEqual(len(at.get("plotly_chart")), 1)
        self.assertEqual(len(at.code), 1)
        self.assertEqual(
            [widget.key for widget in at.number_input],
            [
                "room_x",
                "room_y",
                "room_z",
                "array_center_x",
                "array_center_y",
                "array_center_z",
            ],
        )

        source_data = at.dataframe[0].value
        self.assertEqual(source_data["source"].tolist(), ["Target", "Interference"])
        self.assertTrue(np.allclose(
            source_data.loc[0, ["room_x_m", "room_y_m", "room_z_m"]].to_numpy(dtype=float),
            np.array([6.96592583, 7.67303261, 2.01763809]),
            atol=1e-6,
        ))
        captions = [caption.value for caption in at.caption]
        self.assertTrue(any("Loaded 128 microphones" in caption for caption in captions))
        self.assertTrue(any("same orientation" in caption for caption in captions))

        download_labels = [button.label for button in at.download_button]
        self.assertIn("Download source coordinates (CSV)", download_labels)
        self.assertIn("Download RIR-Generator script (.m)", download_labels)
        self.assertIn("s_interference", at.code[0].value)

    def test_interference_toggle_updates_export_without_hiding_source(self):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        at.toggle(key="interference_enabled").set_value(False).run()

        self.assertFalse(at.exception)
        source_data = at.dataframe[0].value
        row = source_data.loc[source_data["source"] == "Interference"].iloc[0]
        self.assertFalse(bool(row["enabled"]))
        captions = [caption.value for caption in at.caption]
        self.assertTrue(
            any("kept visible in the 3D scene" in caption for caption in captions)
        )
        self.assertNotIn("s_interference", at.code[0].value)

    def test_out_of_room_source_blocks_rir_export(self):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        at.slider(key="target_distance").set_value(8.0).run()
        at.slider(key="target_elevation").set_value(60).run()

        self.assertFalse(at.exception)
        self.assertTrue(at.warning)
        self.assertTrue(at.error)
        self.assertEqual(len(at.code), 0)


if __name__ == "__main__":
    unittest.main()
