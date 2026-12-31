from experiments.Experiment1 import save_results_plot


def test_save_results_plot_writes_png_with_pair_count_label(tmp_path):
    output_path = tmp_path / "experiment1_results.csv"

    plot_path = save_results_plot(
        [(1, 1000, 1.2), (2, 1000, 0.8)],
        1000,
        output_path,
    )

    assert plot_path == tmp_path / "experiment1_results.png"
    assert plot_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
