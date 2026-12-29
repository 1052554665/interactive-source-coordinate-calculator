Build an interactive source-coordinate calculator using **Python (Streamlit)**. It will allow you to adjust azimuth, elevation, and source distance, then automatically calculate the loudspeaker's 3D coordinates relative to the 128-channel microphone-array centre.

An interactive source-coordinate calculator. It allow you to adjust azimuth, elevation, and source distance, then automatically calculate the loudspeaker's 3D coordinates relative to your microphone-array centre.

## Install Streamlit**

Activate your Python environment and install the required packages:

```
conda activate awdpcnn
pip install streamlit numpy pandas matplotlib
```

## Run Streamlit
Run with:
```bash
conda activate awdpcnn
streamlit run source_coordinate_calculator.py
```

# Main Functions
- **Two coordinate systems**
  - Array-centred local coordinates: origin at the microphone-layout geometric centre; `+x` horizontal across the array plane, `+y` perpendicular to the array plane toward its front, `+z` vertically upward. The two `mic_positions.csv` columns are converted **mm → m** and mapped to local `x` and `z`, with local `y = 0`.
  - Room-centred global coordinates: room origin at `(0, 0, 0)`, default **12 × 12 × 4 m**.
  - Local and global axes have the same orientation; the array centre is configurable and room coordinates use pure translation `p_room = p_local + array_centre`.
- **128-microphone visualization** in a rotatable Plotly 3D scene, with room wireframe, array centre, target, interference, dashed source paths, hover coordinates, and Full room / Array close-up views.
- **Independent target and interference controls** for azimuth, elevation, and distance, plus an interference enable toggle that keeps the disabled marker visible but excludes it from RIR export.
- **Coordinate table and CSV download** containing local/room coordinates and in-room status; the azimuth-sweep table is preserved.
- **RIR-Generator export** with downloadable `rir_scene.m` containing `L`, `r` as an N × 3 receiver matrix, `s_target` / `s_interference` as 1 × 3 source vectors, and example `rir_generator` calls.
- **Out-of-room validation** with on-page warnings and blocked export for invalid scenes.