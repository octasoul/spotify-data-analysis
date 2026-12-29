from pathlib import Path
from src.analyze import run_analysis


def test_spotify_eda():
    root = Path(__file__).resolve().parent.parent
    res = run_analysis(root)
    assert res["rows"] == 3500
    assert res["missing_values"] == 0
    assert res["corr_energy_loudness"] > 0.60
    assert res["corr_acoustic_energy"] < -0.25
    assert res["duration_2012_min"] > res["duration_2026_min"]
    for fname in [
        "summary.json",
        "genre_audio_summary.csv",
        "yearly_audio_trends.csv",
        "audio_correlations.csv",
        "spotify_genre_audio_profile.png",
        "spotify_correlation_drivers.png",
        "spotify_popularity_trends.png",
    ]:
        assert (root / "outputs" / fname).exists()
