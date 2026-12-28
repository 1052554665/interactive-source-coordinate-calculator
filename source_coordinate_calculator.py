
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