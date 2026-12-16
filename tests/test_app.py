import numpy as np

from dtvd.app.analytics import DensityMeter, FlowMeter, LineCounter, parse_points, segments_intersect


def test_parse_points_normalised():
    np.testing.assert_allclose(parse_points("0,0.5,1,0.5", 200, 100), [[0, 50], [200, 50]])
    assert parse_points("0.1,0.1;0.9,0.1;0.9,0.9", 10, 10).shape == (3, 2)


def test_segments_intersect():
    assert segments_intersect((5, 0), (5, 10), (0, 5), (10, 5))
    assert not segments_intersect((15, 0), (15, 10), (0, 5), (10, 5))  # crosses the infinite line, not the segment


def test_line_counter_counts_once_with_direction():
    lc = LineCounter(np.array([0.0, 50.0]), np.array([100.0, 50.0]))
    # track 1 goes down across the line, jitters back and forth: counted once
    for t, y in enumerate([40, 45, 55, 48, 60]):
        lc.update([1], [(50.0, float(y))], ["car"], t)
    # track 2 goes up; track 3 passes outside the segment (x=150)
    for t, y in enumerate([60, 40]):
        lc.update([2, 3], [(20.0, float(y)), (150.0, float(y))], ["bus", "car"], t)
    assert lc.total() == 2
    dirs = {name: d for _, _, name, d in lc.events}
    assert dirs["car"] != dirs["bus"]


def test_density_meter_occupancy_and_roi():
    dm = DensityMeter(roi=None, frame_area=100 * 100, thresholds=(0.05, 0.15, 0.30))
    r = dm.measure(np.array([[0, 0, 20, 20], [50, 50, 60, 60]], dtype=float))  # 400 + 100 px of 10000
    assert r["count"] == 2 and abs(r["occupancy"] - 0.05) < 1e-9 and r["level"] == "moderate"
    roi = DensityMeter(roi=parse_points("0,0;0.5,0;0.5,0.5;0,0.5", 100, 100), frame_area=1e4)
    assert roi.measure(np.array([[0, 0, 20, 20], [70, 70, 90, 90]], dtype=float))["count"] == 1


def test_flow_meter_window():
    fm = FlowMeter(window_s=60)
    assert fm.update(3, 30.0) == 6.0  # 3 vehicles in the first 30 s -> 6 / min
    assert fm.update(0, 100.0) == 0.0  # window moved past them


def test_flow_meter_does_not_extrapolate_from_the_first_seconds():
    """One vehicle in the first half second is not 120 vehicles per minute."""
    assert FlowMeter(window_s=60).update(1, 0.5) == 6.0  # counted over at least 10 s
    assert FlowMeter(window_s=5).update(1, 0.5) == 12.0  # a shorter window is its own minimum
