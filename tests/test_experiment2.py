import pytest

from experiments import Experiment2


@pytest.mark.parametrize("target_pairs", [1000, 50])
def test_save_results_plot_uses_bob_distance_and_pair_count(monkeypatch, tmp_path, target_pairs):
    figure, axis = Experiment2.plt.subplots()
    monkeypatch.setattr(Experiment2.plt, "subplots", lambda: (figure, axis))
    plot_path = Experiment2.save_results_plot(
        [(10, 10, target_pairs, 1.2), (0, 20, target_pairs, 2.4)],
        target_pairs,
        tmp_path / "experiment2_results.csv",
    )

    assert plot_path == tmp_path / "experiment2_results.png"
    assert plot_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert list(axis.lines[0].get_xdata()) == [10, 20]
    assert list(axis.lines[0].get_ydata()) == [1.2, 2.4]
    assert axis.get_xlabel() == "Distance from node B [km]"
    assert axis.get_ylabel() == f"Time to {target_pairs} Bell pairs [seconds]"
