import psutil

from dtvd.eval.profile import _peak_rss_mb


def test_peak_memory_is_read_on_every_system():
    """Linux, macOS and Windows report the peak in different units and places; the peak is never below the present use."""
    now = psutil.Process().memory_info().rss / 2**20
    assert 0.95 * now <= _peak_rss_mb() < 50 * now
