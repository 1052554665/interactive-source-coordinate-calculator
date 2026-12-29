You can build an interactive source-coordinate calculator using **Python (Streamlit)**. It will allow you to adjust azimuth, elevation, and source distance, then automatically calculate the loudspeaker's 3D coordinates relative to your 128-channel microphone-array centre.

An interactive source-coordinate calculator. It allow you to adjust azimuth, elevation, and source distance, then automatically calculate the loudspeaker's 3D coordinates relative to your microphone-array centre.
## **1. Install Streamlit**

Activate your Python environment and install the required packages:

```
conda activate awdpcnn
pip install streamlit numpy pandas matplotlib
```

## **2. Create the Python application**

Create a file named `source_coordinate_calculator.py`.

```

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Microphone Array Source Calculator",
    page_icon="🎙️",
    layout="wide"
)

st.title("128-Channel Microphone Array")
st.subheader("Interactive 3D Source-Coordinate Calculator")

st.markdown("""
Calculate loudspeaker positions relative to the microphone-array centre.
Azimuth is measured from the forward +Y direction, and elevation from
the horizontal XY plane.
""")

# --------------------------------------------------
# 1. Input parameters
# --------------------------------------------------

st.sidebar.header("Source Parameters")

azimuth = st.sidebar.slider(
    "Azimuth (degrees)",
    min_value=-90,
    max_value=90,
    value=30,
    step=5
)

elevation = st.sidebar.slider(
    "Elevation (degrees)",
    min_value=-45,
    max_value=45,
    value=15,
    step=5
)

distance = st.sidebar.slider(
    "Source distance (m)",
    min_value=1.0,
    max_value=4.0,
    value=2.0,
    step=0.1
)

# --------------------------------------------------
# 2. Array-centre coordinates
# --------------------------------------------------

st.sidebar.header("Array Centre (Global Coordinates)")

cx = st.sidebar.number_input("Centre X (m)", value=0.0)
cy = st.sidebar.number_input("Centre Y (m)", value=0.0)
cz = st.sidebar.number_input("Centre Z (m)", value=1.5)

# --------------------------------------------------
# 3. Coordinate calculation
# --------------------------------------------------

theta = np.deg2rad(azimuth)
phi = np.deg2rad(elevation)

# Coordinates relative to array centre
x = distance * np.cos(phi) * np.sin(theta)
y = distance * np.cos(phi) * np.cos(theta)
z = distance * np.sin(phi)

relative_position = np.array([x, y, z])

# Global room coordinates
global_position = relative_position + np.array([cx, cy, cz])

# --------------------------------------------------
# 4. Display coordinates
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Relative coordinates")
    st.metric("X (m)", f"{x:.4f}")
    st.metric("Y (m)", f"{y:.4f}")
    st.metric("Z (m)", f"{z:.4f}")

with col2:
    st.markdown("### Global room coordinates")
    st.metric("X (m)", f"{global_position[0]:.4f}")
    st.metric("Y (m)", f"{global_position[1]:.4f}")
    st.metric("Z (m)", f"{global_position[2]:.4f}")

st.markdown("---")

# --------------------------------------------------
# 5. Interactive 3D visualization
# --------------------------------------------------

st.markdown("### 3D Source Position")

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")

# Array centre
ax.scatter(cx, cy, cz, s=100, marker="s",
           label="Array centre")

# Source
ax.scatter(
    *global_position,
    s=150,
    marker="*",
    label="Sound source"
)

# Connection line
ax.plot(
    [cx, global_position[0]],
    [cy, global_position[1]],
    [cz, global_position[2]],
    linestyle="--"
)

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.legend()
ax.set_title("Microphone Array and Source")

st.pyplot(fig)

# --------------------------------------------------
# 6. Coordinate export
# --------------------------------------------------

st.markdown("---")
st.markdown("### Export Source Coordinates")

result = pd.DataFrame({
    "azimuth_deg": [azimuth],
    "elevation_deg": [elevation],
    "distance_m": [distance],
    "relative_x_m": [x],
    "relative_y_m": [y],
    "relative_z_m": [z],
    "global_x_m": [global_position[0]],
    "global_y_m": [global_position[1]],
    "global_z_m": [global_position[2]]
})

st.dataframe(result, use_container_width=True)

st.download_button(
    "Download CSV",
    data=result.to_csv(index=False),
    file_name="source_coordinates.csv",
    mime="text/csv"
)

# --------------------------------------------------
# 7. Generate multiple source positions
# --------------------------------------------------

st.markdown("---")
st.markdown("### Generate Multiple Azimuth Positions")

angles = np.arange(-60, 61, 15)

multi_data = []

for angle in angles:
    a = np.deg2rad(angle)

    px = distance * np.cos(phi) * np.sin(a)
    py = distance * np.cos(phi) * np.cos(a)
    pz = distance * np.sin(phi)

    multi_data.append([
        angle, elevation, distance,
        px, py, pz
    ])

multi_df = pd.DataFrame(
    multi_data,
    columns=[
        "azimuth_deg",
        "elevation_deg",
        "distance_m",
        "x_m",
        "y_m",
        "z_m"
    ]
)

st.dataframe(multi_df, use_container_width=True)

st.download_button(
    "Download Multiple Positions",
    data=multi_df.to_csv(index=False),
    file_name="multiple_source_positions.csv",
    mime="text/csv",
    key="multi_download"
)
```

## **3. Run the application**

In your Ubuntu terminal:

```
streamlit run source_coordinate_calculator.py
```

Streamlit will provide a local URL, usually:

```
http://localhost:8501
```

If you are using Remote SSH, you can forward port 8501 to your local computer.

## **4. Expected coordinate calculation**

For example, with:

- Array centre: $(0,0,1.5)$ m
- Azimuth: $30^\circ$
- Elevation: $15^\circ$
- Distance: 2 m

The relative source coordinates are:

$$ \begin{aligned} x &= 2\cos15^\circ\sin30^\circ=0.966\\ y &= 2\cos15^\circ\cos30^\circ=1.673\\ z &= 2\sin15^\circ=0.518 \end{aligned} $$

The global source position is:

$$ \boxed{\mathbf p_s=[0.966,\ 1.673,\ 2.018]^T\ \mathrm{m}} $$

## **5. Suggested extensions for your MVDR research**

Once the basic application works, I recommend adding three features:

1. **Load** `mic_positions.csv`**:** visualize all 128 microphone positions and the source position in the same 3D coordinate system.
    
2. **Multiple-source placement:** independently configure target and interference azimuths, elevations, and distances.
    
3. **RIR-Generator export:** generate receiver and source coordinate arrays directly in the format required by your RIR simulation script.
    

The third extension would be particularly useful: you could configure an experimental scene interactively, export its coordinates, and use exactly the same geometry for your RIR simulation and real loudspeaker-placement protocol.

---------------------------------------------------------
read this project carefully, adding the following features,
- **Load** `mic_positions.csv`**:** visualize all 128 microphone positions and the source position in the same 3D coordinate system. the unit in the csv file is mm.
- visualize the room: 12 x 12 x 4 m
- **Multiple-source placement:** independently configure target and interference azimuths, elevations, and distances.
- **RIR-Generator export:** generate receiver and source coordinate arrays directly in the format required by your RIR simulation script.

### Added
- **Two coordinate systems**
  - Array-centred local coordinates: `mic_positions.csv` converted from **mm → m**, planar `z = 0`, centred on the microphone-layout geometric centre.
  - Room-centred global coordinates: room origin at `(0, 0, 0)`, default **12 × 12 × 4 m**.
  - Configurable array centre and yaw/pitch/roll orientation with `p_room = R @ p_local + t`.
- **128-microphone visualization** in a rotatable Plotly 3D scene, with room wireframe, array centre, target, interference, dashed source paths, hover coordinates, and Full room / Array close-up views.
- **Independent target and interference controls** for azimuth, elevation, and distance, plus an interference enable toggle that keeps the disabled marker visible but excludes it from RIR export.
- **Coordinate table and CSV download** containing local/room coordinates and in-room status; the azimuth-sweep table is preserved.
- **RIR-Generator export** with downloadable `rir_scene.m` containing `L`, `r` as an N × 3 receiver matrix, `s_target` / `s_interference` as 1 × 3 source vectors, and example `rir_generator` calls.
- **Out-of-room validation** with on-page warnings and blocked export for invalid scenes.

### Files
- Updated `source_coordinate_calculator.py`
- Added `geometry.py`
- Added `requirements.txt`
- Added `tests/test_geometry.py` and `tests/test_app.py`

### Validation
- `python -m unittest discover -s tests -v` — **8 tests passed**.
- Verified the running app through the Streamlit agent API and browser, including source controls, interference toggle, close-up view, and RIR export.
- Installed `plotly` into the `awdpcnn` environment after updating `requirements.txt`.

Run with:
```bash
conda activate awdpcnn
streamlit run source_coordinate_calculator.py
```

------------------------------------------------

check the array-centred local coordinates system:
- for Array-centred coordinate system (local), follow the following axes:
    - $+x$: horizontal direction across the array plane.
    - $+y$: perpendicular to the array plane, pointing toward its front.
    - $+z$: vertically upward.
- **the local (array-centred) and global coordinate axes have the same orientation**.

### Changes made

- **Local axes now follow the required convention**
  - `+X`: horizontal across the array plane
  - `+Y`: perpendicular to the array plane, pointing toward the front
  - `+Z`: vertically upward
- **Local and global axes are now parallel**
  - Removed the Yaw/Pitch/Roll controls and rotation matrix logic.
  - Room coordinates now use pure translation:
    `p_room = p_local + array_centre`
  - Sidebar section renamed to **Array position**.
- **Corrected `mic_positions.csv` mapping**
  - 2-column CSV is converted from mm → m and mapped to local `(x, 0, z)`.
  - Local `y = 0`, so the planar array lies in the vertical **X–Z** plane with `+Y` as its front normal.
  - Centroid offset is removed in local X and Z.
- **Updated UI text and documentation**
  - Page copy, sidebar captions, hover labels, and `REMAME.md` now describe the corrected axis convention and translation-only transform.
- Updated `geometry.py` and `source_coordinate_calculator.py`.

### Validation

- `python -m unittest discover -s tests -v` — **8 tests passed**.
- Verified through the Streamlit agent API and browser:
  - No yaw/pitch/roll controls remain.
  - RIR receiver matrix has room `y ≈ 6.000` with varied `x` and `z`, confirming the vertical X–Z microphone plane.
  - Source coordinates, interference toggle, close-up view, and RIR export all work without exceptions.