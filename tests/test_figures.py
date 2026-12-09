from src.figures import curve


def test_figures_from_saved_metrics():
    rows = [dict(variant="none", condition=cond, accuracy_pct=a, draw_sd_pp=0.3)
            for cond, a in [("clean", 90), ("keep256", 80), ("keep512", 85), ("keep128", 74)]]
    counts, accuracy, sd = curve(rows, "none")
    assert counts == [128, 256, 512, 1024]
    assert accuracy == [74, 80, 85, 90]
    assert sd == [0.3] * 4


def test_tilt_summary_uses_actual_up_direction():
    from src.figures import tilt_band

    assert [tilt_band(y) for y in (1., 0.8, 0., -0.8, -1.)] == ["0-30", "30-150", "30-150", "30-150", "150-180"]
