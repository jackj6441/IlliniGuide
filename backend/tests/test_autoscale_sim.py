from pathlib import Path

import pytest

from scripts.autoscale_sim import SHAPES, Autoscaler, mean_rate, run, warp

SHAPE_FILE = Path(__file__).parents[2] / "artifacts/agent_serving/trace_shape.json"


def test_it_adds_at_once_and_ignores_small_differences() -> None:
    scaler = Autoscaler(target=6)
    assert scaler.replicas(0, 12, 2) == 2
    assert scaler.replicas(15, 13, 2) == 2  # 8% above the target
    assert scaler.replicas(30, 14, 2) == 3
    assert scaler.replicas(45, 500, 3) == 6  # the most it may have


def test_it_removes_one_at_a_time_after_ten_quiet_minutes() -> None:
    scaler = Autoscaler(target=6)
    assert scaler.replicas(0, 24, 4) == 4
    sizes = {}
    current = 4
    for now in range(15, 1200, 15):
        current = scaler.replicas(now, 0, current)
        sizes[now] = current
    assert sizes[600] == 4 and sizes[615] == 3 and sizes[720] == 3 and sizes[735] == 2
    assert current == 1


def test_refused_turns_are_demand_for_two_minutes() -> None:
    scaler = Autoscaler(target=6)
    for _ in range(90):
        scaler.refused(100)
    assert scaler.replicas(105, 12, 2) == 3  # 12 + 8 * 90 / 120 = 18
    assert scaler._shed
    scaler.replicas(221, 12, 3)
    assert not scaler._shed


@pytest.mark.parametrize("name", SHAPES)
def test_warped_arrivals_follow_the_shape(name) -> None:
    shape = SHAPES[name]
    end = shape[-1][0]
    out = warp([end * n / 2000 for n in range(2000)], shape)
    assert out == sorted(out) and 0 <= out[0] and out[-1] <= end
    during_peak = sum(1500 <= t < 2700 for t in out) / 2000
    assert during_peak == pytest.approx(0.8 * 1200 / (mean_rate(shape) * end), abs=0.01)


def test_a_lower_target_buys_better_answers_with_more_gpu_time() -> None:
    low, high = (run(SHAPE_FILE, "sudden peak", target, 180, 1) for target in (4, 10))
    assert low["slo"] > high["slo"] and low["gpu_hours"] > high["gpu_hours"]
    always = run(SHAPE_FILE, "sudden peak", 1, 0, 1, fixed=4)
    assert always["gpu_hours"] == pytest.approx(4) and always["most"] == 4
