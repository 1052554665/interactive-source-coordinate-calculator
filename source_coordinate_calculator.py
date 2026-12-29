from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from geometry import (
    DEFAULT_ARRAY_CENTER_ROOM_M,
    DEFAULT_ROOM_DIMENSIONS_M,
    EXPECTED_MIC_COUNT,
    build_rir_generator_script,
    load_microphone_positions,
    place_source,
    points_in_room,
    transform_local_to_room,
)

MIC_POSITIONS_PATH = Path(__file__).resolve().with_name("mic_positions.csv")
ROOM_COLOR = "#7f8c8d"
MIC_COLOR = "#1f77b4"
TARGET_COLOR = "#d62728"
INTERFERENCE_COLOR = "#ff7f0e"
DISABLED_COLOR = "#9aa0a6"

st.set_page_config(
    page_title="Microphone array source calculator",
    page_icon="🎙️",
    layout="wide",
)


def build_room_wireframe(room_dimensions_m: np.ndarray) -> go.Scatter3d:
    lx, ly, lz = (float(value) for value in room_dimensions_m)
    corners = np.array(
        [
            [0.0, 0.0, 0.0],
            [lx, 0.0, 0.0],
            [lx, ly, 0.0],
            [0.0, ly, 0.0],
            [0.0, 0.0, lz],
            [lx, 0.0, lz],
            [lx, ly, lz],
            [0.0, ly, lz],
        ]
    )
    edges = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )
    x: list[float | None] = []
    y: list[float | None] = []
    z: list[float | None] = []
    for start, end in edges:
        x.extend([corners[start, 0], corners[end, 0], None])
        y.extend([corners[start, 1], corners[end, 1], None])
        z.extend([corners[start, 2], corners[end, 2], None])

    return go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode="lines",
        line={"color": ROOM_COLOR, "width": 3},
        name=f"Room ({lx:g} × {ly:g} × {lz:g} m)",
        hoverinfo="skip",
    )


def build_source_trace(
    name: str,
    room_position: np.ndarray,
    local_position: np.ndarray,
    color: str,
    symbol: str,
    *,
    enabled: bool = True,
) -> go.Scatter3d:
    x, y, z = (float(value) for value in room_position)
    customdata = [
        [
            *[float(value) for value in local_position],
            *[float(value) for value in room_position],
        ]
    ]
    return go.Scatter3d(
        x=[x],
        y=[y],
        z=[z],
        mode="markers",
        marker={
            "size": 10 if enabled else 8,
            "symbol": symbol,
            "color": color,
            "opacity": 0.95 if enabled else 0.6,
            "line": {"color": color, "width": 1},
        },
        name=name,
        customdata=customdata,
        hovertemplate=(
            f"{name}<br>"
            "Local: (%{customdata[0]:.4f}, %{customdata[1]:.4f}, %{customdata[2]:.4f}) m<br>"
            "Room: (%{customdata[3]:.4f}, %{customdata[4]:.4f}, %{customdata[5]:.4f}) m"
            "<extra></extra>"
        ),
    )


def build_scene_figure(
    room_dimensions_m: np.ndarray,
    array_center_room_m: np.ndarray,
    microphones_local_m: np.ndarray | None,
    microphones_room_m: np.ndarray | None,
    target_local_m: np.ndarray,
    target_room_m: np.ndarray,
    interference_local_m: np.ndarray,
    interference_room_m: np.ndarray,
    interference_enabled: bool,
    view_mode: str,
) -> go.Figure:
    lx, ly, lz = (float(value) for value in room_dimensions_m)
    fig = go.Figure()

    fig.add_trace(
        go.Mesh3d(
            x=[0.0, lx, lx, 0.0],
            y=[0.0, 0.0, ly, ly],
            z=[0.0, 0.0, 0.0, 0.0],
            color=ROOM_COLOR,
            opacity=0.08,
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(build_room_wireframe(room_dimensions_m))

    if (
        microphones_local_m is not None
        and microphones_room_m is not None
        and len(microphones_room_m) > 0
    ):
        microphone_indices = np.arange(1, len(microphones_room_m) + 1, dtype=float)
        microphone_customdata = np.column_stack(
            [microphone_indices, microphones_local_m, microphones_room_m]
        )
        fig.add_trace(
            go.Scatter3d(
                x=microphones_room_m[:, 0],
                y=microphones_room_m[:, 1],
                z=microphones_room_m[:, 2],
                mode="markers",
                marker={"size": 3, "color": MIC_COLOR, "opacity": 0.9},
                name=f"Microphones ({len(microphones_room_m)})",
                customdata=microphone_customdata,
                hovertemplate=(
                    "Microphone %{customdata[0]:.0f}<br>"
                    "Local: (%{customdata[1]:.4f}, %{customdata[2]:.4f}, %{customdata[3]:.4f}) m<br>"
                    "Room: (%{customdata[4]:.4f}, %{customdata[5]:.4f}, %{customdata[6]:.4f}) m"
                    "<extra></extra>"
                ),
            )
        )

    fig.add_trace(
        go.Scatter3d(
            x=[float(array_center_room_m[0])],
            y=[float(array_center_room_m[1])],
            z=[float(array_center_room_m[2])],
            mode="markers",
            marker={"size": 8, "symbol": "square", "color": "#2c3e50"},
            name="Array centre",
            hovertemplate=(
                "Array centre<br>"
                f"Room: ({array_center_room_m[0]:.4f}, {array_center_room_m[1]:.4f}, "
                f"{array_center_room_m[2]:.4f}) m<extra></extra>"
            ),
        )
    )

    connection_specs = [
        ("Target", target_room_m, TARGET_COLOR, True, "dash"),
        (
            "Interference",
            interference_room_m,
            INTERFERENCE_COLOR if interference_enabled else DISABLED_COLOR,
            interference_enabled,
            "dash" if interference_enabled else "dot",
        ),
    ]
    for label, position, color, enabled, dash in connection_specs:
        fig.add_trace(
            go.Scatter3d(
                x=[float(array_center_room_m[0]), float(position[0])],
                y=[float(array_center_room_m[1]), float(position[1])],
                z=[float(array_center_room_m[2]), float(position[2])],
                mode="lines",
                line={
                    "color": color,
                    "width": 3,
                    "dash": dash,
                },
                name=f"{label} path",
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        build_source_trace(
            "Target source",
            target_room_m,
            target_local_m,
            TARGET_COLOR,
            "diamond",
            enabled=True,
        )
    )
    fig.add_trace(
        build_source_trace(
            "Interference source"
            if interference_enabled
            else "Interference source (disabled)",
            interference_room_m,
            interference_local_m,
            INTERFERENCE_COLOR if interference_enabled else DISABLED_COLOR,
            "cross" if interference_enabled else "x",
            enabled=interference_enabled,
        )
    )

    if view_mode == "Array close-up":
        if microphones_room_m is not None and len(microphones_room_m) > 0:
            mic_min = microphones_room_m.min(axis=0)
            mic_max = microphones_room_m.max(axis=0)
            centre = (mic_min + mic_max) / 2.0
            half_span = max(float(np.max(mic_max - mic_min)) * 0.65, 0.15)
        else:
            centre = np.asarray(array_center_room_m, dtype=float)
            half_span = 0.25
        x_range = [float(centre[0] - half_span), float(centre[0] + half_span)]
        y_range = [float(centre[1] - half_span), float(centre[1] + half_span)]
        z_range = [float(centre[2] - half_span), float(centre[2] + half_span)]
        aspectratio = {"x": 1.0, "y": 1.0, "z": 1.0}
    else:
        x_range = [0.0, lx]
        y_range = [0.0, ly]
        z_range = [0.0, lz]
        max_dimension = max(lx, ly, lz)
        aspectratio = {
            "x": lx / max_dimension,
            "y": ly / max_dimension,
            "z": lz / max_dimension,
        }

    fig.update_layout(
        height=650,
        margin={"l": 0, "r": 0, "t": 50, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        uirevision=f"room-scene-{view_mode}",
        hovermode="closest",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.0,
            "x": 0.0,
        },
        scene={
            "xaxis": {"title": "X (m)", "range": x_range},
            "yaxis": {"title": "Y (m)", "range": y_range},
            "zaxis": {"title": "Z (m)", "range": z_range},
            "aspectmode": "manual",
            "aspectratio": aspectratio,
        },
    )
    return fig


st.title("128-channel microphone array")
st.subheader("Interactive 3D source-coordinate calculator")
st.markdown(
    """
    Configure the room, microphone array, and loudspeaker positions in two linked
    coordinate systems: an **array-centred local frame** for direction-of-arrival
    and beamforming work, and a **room-centred global frame** for RIR simulation
    and physical placement.

    The local frame uses **+X** horizontally across the array plane, **+Y**
    perpendicular to the array plane toward its front, and **+Z** vertically
    upward. Local and global axes have the **same orientation**, so room
    coordinates are obtained by pure translation: `p_room = p_local + array_centre`.
    """
)

mic_array = None
mic_error: str | None = None
try:
    mic_array = load_microphone_positions(MIC_POSITIONS_PATH)
except (FileNotFoundError, ValueError) as exc:
    mic_error = str(exc)

with st.sidebar:
    st.header("Room")
    room_x = st.number_input(
        "Room length X (m)",
        min_value=0.1,
        max_value=100.0,
        value=float(DEFAULT_ROOM_DIMENSIONS_M[0]),
        step=0.1,
        format="%.2f",
        key="room_x",
    )
    room_y = st.number_input(
        "Room width Y (m)",
        min_value=0.1,
        max_value=100.0,
        value=float(DEFAULT_ROOM_DIMENSIONS_M[1]),
        step=0.1,
        format="%.2f",
        key="room_y",
    )
    room_z = st.number_input(
        "Room height Z (m)",
        min_value=0.1,
        max_value=100.0,
        value=float(DEFAULT_ROOM_DIMENSIONS_M[2]),
        step=0.1,
        format="%.2f",
        key="room_z",
    )
    st.caption("Room origin: lower-left-front corner (0, 0, 0).")

    st.header("Array position")
    array_center_x = st.number_input(
        "Array centre X (m)",
        value=float(DEFAULT_ARRAY_CENTER_ROOM_M[0]),
        step=0.1,
        format="%.3f",
        key="array_center_x",
    )
    array_center_y = st.number_input(
        "Array centre Y (m)",
        value=float(DEFAULT_ARRAY_CENTER_ROOM_M[1]),
        step=0.1,
        format="%.3f",
        key="array_center_y",
    )
    array_center_z = st.number_input(
        "Array centre Z (m)",
        value=float(DEFAULT_ARRAY_CENTER_ROOM_M[2]),
        step=0.1,
        format="%.3f",
        key="array_center_z",
    )
    st.caption(
        "These coordinates place the array origin in the room frame. "
        "Local and global axes have the same orientation; only translation is applied."
    )
    st.caption(
        "Local axes: +X horizontally across the array plane, +Y perpendicular "
        "to the array plane toward its front, +Z vertically upward."
    )

    if mic_array is not None:
        st.caption(
            f"Loaded {mic_array.count} microphones from `mic_positions.csv` "
            "(2 columns mapped to local X and Z in mm, with local Y = 0; "
            "layout centroid set to the local origin)."
        )
        st.caption(
            "Removed layout centroid offset (X, Z): "
            f"({mic_array.centroid_m[0] * 1000:.2f}, "
            f"{mic_array.centroid_m[2] * 1000:.2f}) mm."
        )
    else:
        st.error(f"Could not load `mic_positions.csv`: {mic_error}")

room_dimensions = np.array(
    [float(room_x), float(room_y), float(room_z)], dtype=float
)
array_center = np.array(
    [float(array_center_x), float(array_center_y), float(array_center_z)],
    dtype=float,
)

if mic_array is not None:
    microphones_local = mic_array.local_positions_m
    microphones_room = transform_local_to_room(
        microphones_local,
        array_center,
    )
    microphones_inside = points_in_room(microphones_room, room_dimensions)
    microphones_outside_count = int(np.sum(~microphones_inside))
else:
    microphones_local = None
    microphones_room = None
    microphones_outside_count = 0

st.subheader("Source placement")
st.caption(
    "Azimuth is measured from local +Y (array front normal) toward +X; "
    "elevation is measured from the local XY plane upward. Room coordinates "
    "add the array centre to the local coordinates because both frames have "
    "the same orientation."
)

target_col, interference_col = st.columns(2, gap="large")
with target_col:
    with st.card("Target source", icon=":material/my_location:"):
        target_azimuth = st.slider(
            "Azimuth (deg)",
            min_value=-180,
            max_value=180,
            value=30,
            step=5,
            key="target_azimuth",
        )
        target_elevation = st.slider(
            "Elevation (deg)",
            min_value=-90,
            max_value=90,
            value=15,
            step=5,
            key="target_elevation",
        )
        target_distance = st.slider(
            "Distance (m)",
            min_value=0.5,
            max_value=8.0,
            value=2.0,
            step=0.1,
            key="target_distance",
        )
        target_local, target_room = place_source(
            target_azimuth,
            target_elevation,
            target_distance,
            array_center,
        )
        target_inside = bool(points_in_room(target_room, room_dimensions))
        st.caption(
            "Local: "
            f"({target_local[0]:.4f}, {target_local[1]:.4f}, {target_local[2]:.4f}) m"
        )
        st.caption(
            "Room: "
            f"({target_room[0]:.4f}, {target_room[1]:.4f}, {target_room[2]:.4f}) m"
        )
        if not target_inside:
            st.warning("Target source is outside the room bounds.")

with interference_col:
    with st.card("Interference source", icon=":material/graphic_eq:"):
        interference_enabled = st.toggle(
            "Enable interference source",
            value=True,
            key="interference_enabled",
        )
        interference_azimuth = st.slider(
            "Azimuth (deg)",
            min_value=-180,
            max_value=180,
            value=-45,
            step=5,
            key="interference_azimuth",
        )
        interference_elevation = st.slider(
            "Elevation (deg)",
            min_value=-90,
            max_value=90,
            value=-10,
            step=5,
            key="interference_elevation",
        )
        interference_distance = st.slider(
            "Distance (m)",
            min_value=0.5,
            max_value=8.0,
            value=2.5,
            step=0.1,
            key="interference_distance",
        )
        interference_local, interference_room = place_source(
            interference_azimuth,
            interference_elevation,
            interference_distance,
            array_center,
        )
        interference_inside = bool(
            points_in_room(interference_room, room_dimensions)
        )
        if interference_enabled:
            status = "Active: included in the RIR-Generator export."
        else:
            status = "Disabled: kept visible in the 3D scene but omitted from export."
        st.caption(status)
        st.caption(
            "Local: "
            f"({interference_local[0]:.4f}, {interference_local[1]:.4f}, "
            f"{interference_local[2]:.4f}) m"
        )
        st.caption(
            "Room: "
            f"({interference_room[0]:.4f}, {interference_room[1]:.4f}, "
            f"{interference_room[2]:.4f}) m"
        )
        if interference_enabled and not interference_inside:
            st.warning("Interference source is outside the room bounds.")

if mic_error is not None:
    st.error(f"Could not load `{MIC_POSITIONS_PATH.name}`: {mic_error}")
elif mic_array is not None and mic_array.count != EXPECTED_MIC_COUNT:
    st.warning(
        f"Expected {EXPECTED_MIC_COUNT} microphones in "
        f"`{MIC_POSITIONS_PATH.name}`, found {mic_array.count}. "
        "All loaded positions are shown."
    )

if mic_array is not None and microphones_outside_count > 0:
    st.warning(
        f"{microphones_outside_count} microphone(s) are outside the room bounds. "
        "Move the array centre or increase the room dimensions."
    )

scene_header_col, view_col = st.columns([3, 1], vertical_alignment="bottom")
with scene_header_col:
    st.subheader("3D room and source geometry")
with view_col:
    selected_view = st.segmented_control(
        "3D view",
        options=["Full room", "Array close-up"],
        default="Full room",
        required=True,
        key="scene_view",
    )
view_mode = selected_view or "Full room"

st.caption(
    "Drag to orbit, scroll to zoom, and hover over points to inspect local and "
    "room coordinates. The room frame origin is the lower-left-front corner."
)

scene_figure = build_scene_figure(
    room_dimensions_m=room_dimensions,
    array_center_room_m=array_center,
    microphones_local_m=microphones_local,
    microphones_room_m=microphones_room,
    target_local_m=target_local,
    target_room_m=target_room,
    interference_local_m=interference_local,
    interference_room_m=interference_room,
    interference_enabled=interference_enabled,
    view_mode=view_mode,
)
st.plotly_chart(
    scene_figure,
    width="stretch",
    height=650,
    theme="streamlit",
    config={"displaylogo": False},
    key="room_scene_chart",
    alt=(
        f"3D view of a {room_dimensions[0]:g} by {room_dimensions[1]:g} by "
        f"{room_dimensions[2]:g} metre room showing "
        f"{mic_array.count if mic_array is not None else 0} microphones, "
        "the array centre, a target source, and an interference source."
    ),
)

source_rows = [
    {
        "source": "Target",
        "enabled": True,
        "azimuth_deg": float(target_azimuth),
        "elevation_deg": float(target_elevation),
        "distance_m": float(target_distance),
        "local_x_m": float(target_local[0]),
        "local_y_m": float(target_local[1]),
        "local_z_m": float(target_local[2]),
        "room_x_m": float(target_room[0]),
        "room_y_m": float(target_room[1]),
        "room_z_m": float(target_room[2]),
        "inside_room": target_inside,
    },
    {
        "source": "Interference",
        "enabled": bool(interference_enabled),
        "azimuth_deg": float(interference_azimuth),
        "elevation_deg": float(interference_elevation),
        "distance_m": float(interference_distance),
        "local_x_m": float(interference_local[0]),
        "local_y_m": float(interference_local[1]),
        "local_z_m": float(interference_local[2]),
        "room_x_m": float(interference_room[0]),
        "room_y_m": float(interference_room[1]),
        "room_z_m": float(interference_room[2]),
        "inside_room": interference_inside,
    },
]
source_coordinates = pd.DataFrame(source_rows)

source_column_config = {
    "source": st.column_config.TextColumn("Source"),
    "enabled": st.column_config.CheckboxColumn("Enabled"),
    "azimuth_deg": st.column_config.NumberColumn("Azimuth (deg)", format="%.1f"),
    "elevation_deg": st.column_config.NumberColumn(
        "Elevation (deg)", format="%.1f"
    ),
    "distance_m": st.column_config.NumberColumn("Distance (m)", format="%.4f"),
    "local_x_m": st.column_config.NumberColumn("Local X (m)", format="%.4f"),
    "local_y_m": st.column_config.NumberColumn("Local Y (m)", format="%.4f"),
    "local_z_m": st.column_config.NumberColumn("Local Z (m)", format="%.4f"),
    "room_x_m": st.column_config.NumberColumn("Room X (m)", format="%.4f"),
    "room_y_m": st.column_config.NumberColumn("Room Y (m)", format="%.4f"),
    "room_z_m": st.column_config.NumberColumn("Room Z (m)", format="%.4f"),
    "inside_room": st.column_config.CheckboxColumn("Inside room"),
}

st.subheader("Source coordinates")
st.dataframe(
    source_coordinates,
    hide_index=True,
    width="stretch",
    column_config=source_column_config,
    alt="Local and room coordinates for the target and interference sources",
)
st.download_button(
    "Download source coordinates (CSV)",
    data=source_coordinates.to_csv(index=False),
    file_name="source_coordinates.csv",
    mime="text/csv",
    icon=":material/download:",
    key="source_csv_download",
)

export_valid = (
    mic_array is not None
    and mic_array.count > 0
    and microphones_outside_count == 0
    and target_inside
    and (interference_inside if interference_enabled else True)
)

st.subheader("RIR-Generator export")
st.caption(
    "Room-centred arrays in metres, formatted for `RIR-Generator`: "
    "`r` is the receiver matrix (N × 3), `s_target` and `s_interference` are "
    "source vectors (1 × 3), and `L` is the room size (1 × 3)."
)

if not export_valid or microphones_room is None:
    st.error(
        "RIR-Generator export is unavailable until `mic_positions.csv` loads "
        "and every microphone and active source lies inside the room."
    )
else:
    rir_script = build_rir_generator_script(
        receiver_positions_room_m=microphones_room,
        room_dimensions_m=room_dimensions,
        target_position_room_m=target_room,
        interference_position_room_m=(
            interference_room if interference_enabled else None
        ),
    )
    st.code(rir_script, language="matlab", height=360)
    st.download_button(
        "Download RIR-Generator script (.m)",
        data=rir_script,
        file_name="rir_scene.m",
        mime="text/plain",
        icon=":material/download:",
        key="rir_script_download",
    )
    if not interference_enabled:
        st.caption(
            "The interference source is disabled, so `s_interference` and its "
            "example `rir_generator` call are omitted from the exported script."
        )

with st.expander("Azimuth sweep", expanded=False):
    st.caption(
        "Generates positions from -60° to 60° in 15° steps using the target "
        "elevation and distance, transformed into the current room frame."
    )
    sweep_rows = []
    for angle in np.arange(-60, 61, 15):
        sweep_local, sweep_room = place_source(
            float(angle),
            target_elevation,
            target_distance,
            array_center,
        )
        sweep_rows.append(
            {
                "azimuth_deg": float(angle),
                "elevation_deg": float(target_elevation),
                "distance_m": float(target_distance),
                "local_x_m": float(sweep_local[0]),
                "local_y_m": float(sweep_local[1]),
                "local_z_m": float(sweep_local[2]),
                "room_x_m": float(sweep_room[0]),
                "room_y_m": float(sweep_room[1]),
                "room_z_m": float(sweep_room[2]),
                "inside_room": bool(points_in_room(sweep_room, room_dimensions)),
            }
        )

    sweep_data = pd.DataFrame(sweep_rows)
    st.dataframe(
        sweep_data,
        hide_index=True,
        width="stretch",
        alt="Azimuth sweep positions in local and room coordinates",
    )
    st.download_button(
        "Download azimuth sweep (CSV)",
        data=sweep_data.to_csv(index=False),
        file_name="multiple_source_positions.csv",
        mime="text/csv",
        icon=":material/download:",
        key="azimuth_sweep_download",
    )