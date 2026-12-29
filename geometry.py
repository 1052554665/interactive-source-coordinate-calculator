from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MM_PER_M = 1000.0
EXPECTED_MIC_COUNT = 128
DEFAULT_ROOM_DIMENSIONS_M = np.array([12.0, 12.0, 4.0])
DEFAULT_ARRAY_CENTER_ROOM_M = np.array([6.0, 6.0, 1.5])


@dataclass(frozen=True)
class MicrophoneArrayGeometry:
    local_positions_m: np.ndarray
    centroid_m: np.ndarray

    @property
    def count(self) -> int:
        return int(self.local_positions_m.shape[0])


def load_microphone_positions(csv_path: str | Path) -> MicrophoneArrayGeometry:
    """Load mic coordinates in mm into the array-centred local frame.

    Two-column files map to local (x, z) with y = 0 so the planar array lies
    in the vertical X-Z plane with +y as its front normal. Three-column files
    are interpreted as local (x, y, z).
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Microphone position file not found: {path}")

    raw = pd.read_csv(path, header=None, comment="#")
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    if raw.empty:
        raise ValueError(f"{path.name} contains no microphone positions.")

    try:
        numeric = raw.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError):
        if len(raw) <= 1:
            raise ValueError(
                f"{path.name} does not contain numeric microphone coordinates."
            ) from None
        numeric = raw.iloc[1:].apply(pd.to_numeric, errors="raise")

    if numeric.shape[1] not in (2, 3):
        raise ValueError(
            f"{path.name} must contain 2 (x, z) or 3 (x, y, z) coordinate columns; "
            f"found {numeric.shape[1]}."
        )

    positions_mm = numeric.to_numpy(dtype=float)
    if not np.all(np.isfinite(positions_mm)):
        raise ValueError(f"{path.name} contains non-finite coordinate values.")

    positions_m = positions_mm / MM_PER_M
    if positions_m.shape[1] == 2:
        positions_m = np.column_stack(
            [positions_m[:, 0], np.zeros(len(positions_m)), positions_m[:, 1]]
        )

    centroid_m = positions_m.mean(axis=0)
    local_positions_m = positions_m - centroid_m
    return MicrophoneArrayGeometry(
        local_positions_m=local_positions_m,
        centroid_m=centroid_m,
    )


def transform_local_to_room(
    local_positions_m: np.ndarray,
    array_center_room_m: np.ndarray,
) -> np.ndarray:
    points = np.asarray(local_positions_m, dtype=float)
    if points.ndim not in (1, 2) or points.shape[-1] != 3:
        raise ValueError("Local coordinates must have shape (3,) or (N, 3).")

    center = np.asarray(array_center_room_m, dtype=float).reshape(3)
    return points + center


def spherical_to_local(
    azimuth_deg: float,
    elevation_deg: float,
    distance_m: float,
) -> np.ndarray:
    if distance_m < 0:
        raise ValueError("Source distance must be non-negative.")

    azimuth = np.deg2rad(azimuth_deg)
    elevation = np.deg2rad(elevation_deg)
    return distance_m * np.array(
        [
            np.cos(elevation) * np.sin(azimuth),
            np.cos(elevation) * np.cos(azimuth),
            np.sin(elevation),
        ]
    )


def place_source(
    azimuth_deg: float,
    elevation_deg: float,
    distance_m: float,
    array_center_room_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    local_position = spherical_to_local(azimuth_deg, elevation_deg, distance_m)
    room_position = transform_local_to_room(local_position, array_center_room_m)
    return local_position, room_position


def points_in_room(
    points: np.ndarray,
    room_dimensions_m: np.ndarray,
    tolerance: float = 1e-9,
) -> np.ndarray:
    coordinates = np.asarray(points, dtype=float)
    if coordinates.ndim not in (1, 2) or coordinates.shape[-1] != 3:
        raise ValueError("Points must have shape (3,) or (N, 3).")

    dimensions = np.asarray(room_dimensions_m, dtype=float).reshape(3)
    if np.any(dimensions <= 0):
        raise ValueError("Room dimensions must all be positive.")

    return np.all(
        (coordinates >= -tolerance) & (coordinates <= dimensions + tolerance),
        axis=-1,
    )


def _format_matlab_scalar(value: float) -> str:
    rounded = round(float(value), 6)
    if np.isclose(rounded, round(rounded), atol=1e-9):
        return str(int(round(rounded)))
    return f"{rounded:.6f}".rstrip("0").rstrip(".")


def format_matlab_vector(name: str, values: np.ndarray) -> str:
    array = np.asarray(values, dtype=float).reshape(-1)
    elements = " ".join(_format_matlab_scalar(value) for value in array)
    return f"{name} = [{elements}];"


def format_matlab_matrix(name: str, points: np.ndarray, precision: int = 6) -> str:
    array = np.asarray(points, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] == 0:
        raise ValueError("MATLAB coordinate arrays must have shape (N, 3).")

    rows = [
        " ".join(f"{value:.{precision}f}" for value in row)
        for row in array
    ]
    if len(rows) == 1:
        return f"{name} = [{rows[0]}];"

    body = "\n".join(f"    {row};" for row in rows)
    return f"{name} = [\n{body}\n];"


def build_rir_generator_script(
    receiver_positions_room_m: np.ndarray,
    room_dimensions_m: np.ndarray,
    target_position_room_m: np.ndarray,
    interference_position_room_m: np.ndarray | None = None,
    *,
    c: float = 340.0,
    fs: float = 16000.0,
    beta: float = 0.4,
    n_samples: int = 4096,
) -> str:
    receivers = np.asarray(receiver_positions_room_m, dtype=float)
    if receivers.ndim != 2 or receivers.shape[1] != 3 or receivers.shape[0] == 0:
        raise ValueError("Receiver positions must have shape (N, 3).")

    target = np.asarray(target_position_room_m, dtype=float).reshape(3)
    interference = (
        None
        if interference_position_room_m is None
        else np.asarray(interference_position_room_m, dtype=float).reshape(3)
    )

    lines = [
        "% RIR-Generator scene exported from the interactive source-coordinate calculator.",
        "% All coordinates are in metres in the room-centred coordinate system.",
        "",
        f"c = {_format_matlab_scalar(c)};",
        f"fs = {_format_matlab_scalar(fs)};",
        f"beta = {_format_matlab_scalar(beta)};",
        f"n = {int(n_samples)};",
        "",
        "% Room dimensions [Lx Ly Lz] (m)",
        format_matlab_vector("L", room_dimensions_m),
        "",
        f"% Receiver positions [x y z] (m), {receivers.shape[0]} x 3",
        format_matlab_matrix("r", receivers),
        "",
        "% Target source position [x y z] (m)",
        format_matlab_matrix("s_target", target),
        "",
    ]

    if interference is not None:
        lines.extend(
            [
                "% Interference source position [x y z] (m)",
                format_matlab_matrix("s_interference", interference),
                "",
            ]
        )

    lines.extend(
        [
            "% Example RIR-Generator calls; adjust c, fs, beta, and n as needed.",
            "h_target = rir_generator(c, fs, r, s_target, L, beta, n);",
        ]
    )
    if interference is not None:
        lines.append(
            "h_interference = rir_generator(c, fs, r, s_interference, L, beta, n);"
        )

    return "\n".join(lines) + "\n"
