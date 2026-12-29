import unittest
from pathlib import Path

import numpy as np

from geometry import (
    DEFAULT_ARRAY_CENTER_ROOM_M,
    DEFAULT_ROOM_DIMENSIONS_M,
    build_rir_generator_script,
    load_microphone_positions,
    place_source,
    points_in_room,
    transform_local_to_room,
)

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "mic_positions.csv"


class GeometryTests(unittest.TestCase):
    def test_load_microphones_maps_to_local_xz_plane_in_metres(self):
        mic_array = load_microphone_positions(CSV_PATH)

        self.assertEqual(mic_array.count, 128)
        self.assertEqual(mic_array.local_positions_m.shape, (128, 3))
        self.assertTrue(np.allclose(mic_array.local_positions_m[:, 1], 0.0))
        self.assertGreater(np.ptp(mic_array.local_positions_m[:, 0]), 0.1)
        self.assertGreater(np.ptp(mic_array.local_positions_m[:, 2]), 0.1)
        self.assertTrue(
            np.allclose(mic_array.local_positions_m.mean(axis=0), np.zeros(3))
        )
        self.assertTrue(
            np.allclose(
                mic_array.centroid_m * 1000.0,
                np.array([0.7759375, 0.0, 1.1002578125]),
            )
        )

    def test_translation_builds_room_coordinates(self):
        room_position = transform_local_to_room(
            np.array([1.0, 2.0, 3.0]),
            np.array([6.0, 6.0, 1.5]),
        )
        self.assertTrue(np.allclose(room_position, np.array([7.0, 8.0, 4.5])))

        shifted = transform_local_to_room(
            np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 0.5]]),
            np.array([6.0, 6.0, 1.5]),
        )
        self.assertTrue(
            np.allclose(shifted - shifted[0], np.array([[0.0, 0.0, 0.0], [-2.0, -2.0, -2.5]]))
        )

    def test_source_convention_matches_existing_calculator(self):
        local, room = place_source(
            azimuth_deg=30.0,
            elevation_deg=15.0,
            distance_m=2.0,
            array_center_room_m=np.array([0.0, 0.0, 1.5]),
        )

        self.assertTrue(
            np.allclose(
                local,
                np.array([0.9659258263, 1.6730326075, 0.5176380902]),
            )
        )
        self.assertTrue(
            np.allclose(
                room,
                np.array([0.9659258263, 1.6730326075, 2.0176380902]),
            )
        )

    def test_room_bounds_check(self):
        inside = points_in_room(
            np.array([6.0, 6.0, 1.5]), DEFAULT_ROOM_DIMENSIONS_M
        )
        boundary = points_in_room(
            np.array([0.0, 12.0, 4.0]), DEFAULT_ROOM_DIMENSIONS_M
        )
        outside = points_in_room(
            np.array([12.1, 6.0, 1.5]), DEFAULT_ROOM_DIMENSIONS_M
        )
        batch = points_in_room(
            np.array([[6.0, 6.0, 1.5], [13.0, 6.0, 1.5]]),
            DEFAULT_ROOM_DIMENSIONS_M,
        )

        self.assertTrue(inside)
        self.assertTrue(boundary)
        self.assertFalse(outside)
        self.assertTrue(np.array_equal(batch, np.array([True, False])))

    def test_rir_generator_script_contains_required_arrays(self):
        mic_array = load_microphone_positions(CSV_PATH)
        receivers = transform_local_to_room(
            mic_array.local_positions_m, DEFAULT_ARRAY_CENTER_ROOM_M
        )
        target_room = place_source(
            30.0, 15.0, 2.0, DEFAULT_ARRAY_CENTER_ROOM_M
        )[1]
        interference_room = place_source(
            -45.0, -10.0, 2.5, DEFAULT_ARRAY_CENTER_ROOM_M
        )[1]

        script = build_rir_generator_script(
            receiver_positions_room_m=receivers,
            room_dimensions_m=DEFAULT_ROOM_DIMENSIONS_M,
            target_position_room_m=target_room,
            interference_position_room_m=interference_room,
        )

        self.assertIn("L = [12 12 4];", script)
        self.assertIn("r = [", script)
        self.assertIn("128 x 3", script)
        self.assertIn("s_target = [", script)
        self.assertIn("s_interference = [", script)
        self.assertIn(
            "h_target = rir_generator(c, fs, r, s_target, L, beta, n);",
            script,
        )
        self.assertIn(
            "h_interference = rir_generator(c, fs, r, s_interference, L, beta, n);",
            script,
        )

        target_only_script = build_rir_generator_script(
            receiver_positions_room_m=receivers,
            room_dimensions_m=DEFAULT_ROOM_DIMENSIONS_M,
            target_position_room_m=target_room,
        )
        self.assertNotIn("s_interference", target_only_script)
        self.assertNotIn("h_interference", target_only_script)


if __name__ == "__main__":
    unittest.main()
