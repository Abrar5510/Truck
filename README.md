# Self-Driving Truck (prototype)

A Python sketch of a truck driving stack: perception models, sensor fusion, planning, control and Blender scenes.

**Status: prototype, not a working self-driving system.** No trained weights or datasets are included, so the
perception networks do not produce meaningful detections. There are no sensor or vehicle interfaces: the main
loop runs on simulated data.

## What is in the code

| Part | File | What it does |
|---|---|---|
| Lane detection | `src/computer_vision/models/lane_detection.py` | U-Net style segmentation on ResNet50, polynomial lane fit |
| Object detection | `src/computer_vision/models/object_detection.py` | YOLOv8-like network written in PyTorch |
| Traffic signs | `src/computer_vision/models/traffic_sign_recognition.py` | Small CNN classifier |
| Sensor fusion | `src/sensor_fusion/ekf.py` | Extended Kalman filter (GPS, IMU, wheel encoder) |
| Planning | `src/planning/path_planner.py` | Frenet-frame quintic trajectories and lane-change rules |
| Control | `src/control/controller.py` | Stanley, pure pursuit, simplified MPC, PID speed control |
| 3D | `blender_scripts/` | Truck model and road environment |

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python -m pytest tests                  # planning and control tests
python src/planning/path_planner.py     # same pattern for control/ and sensor_fusion/
python examples/demo_lane_detection.py  # downloads ResNet50 ImageNet weights on first run
python main.py --simulation             # runs until Ctrl+C; also downloads ResNet50 weights
blender --background --python blender_scripts/truck_model.py   # untested
```

## Known limits

- Every detected object, including signs, is treated as a stationary obstacle in the ego lane.
- The 5 m collision radius is wider than a lane, so passing a stopped obstacle is rejected.
- `config/vehicle_config.yaml` has no `planning` section, so the planner uses its defaults.

`docs/` holds design and research notes; they describe more than what is implemented.

MIT licence, see [LICENSE](LICENSE).
