from src.control.controller import VehicleController
from src.planning.path_planner import BehaviorState, PathPlanner

ROAD = [(float(i), 0.0) for i in range(500)]


def plan(v, obstacles=()):
    state = {'x': 0.0, 'y': 0.0, 'v': v, 'lane': 0}
    return PathPlanner({}).plan(ROAD, state, list(obstacles))


def test_open_road_does_not_emergency_stop():
    for v in (i * 0.5 for i in range(61)):  # 0 to 30 m/s
        assert plan(v).behavior != BehaviorState.EMERGENCY_STOP


def test_slow_vehicle_ahead_overtakes_on_the_left():
    car = {'lane': 0, 'distance': 60.0, 'velocity': 0.0}
    behavior, targets = PathPlanner({}).behavioral_planner.decide_behavior(0, 20.0, [car])
    assert behavior == BehaviorState.LANE_CHANGE_LEFT
    assert targets[-1] > 0  # positive offset is left of the path


def test_stanley_steers_back_towards_the_path():
    path = [{'x': float(i), 'y': 0.0, 'theta': 0.0, 'v': 10.0} for i in range(50)]
    for y in (1.0, -1.0):
        command = VehicleController().compute_control({'x': 0.0, 'y': y, 'theta': 0.0, 'v': 10.0}, path)
        assert command.steering * y < 0
