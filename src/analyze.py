import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


def run_analysis(project_root: Path | None = None) -> dict:
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    data_path = root / "data" / "spotify_tracks.csv"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    df["duration_min"] = df["duration_ms"] / 60000.0
    df["popularity_tier"] = pd.cut(
        df["popularity"],
        bins=[-1, 49, 74, 101],
        labels=["Niche (<50)", "Mainstream (50-74)", "Hit (75+)"],
    )

    genre_summary = (
        df.groupby("genre")
        .agg(
            tracks=("track_id", "count"),
            avg_popularity=("popularity", "mean"),
            median_streams_m=("streams_millions", "median"),
            total_streams_m=("streams_millions", "sum"),
            avg_danceability=("danceability", "mean"),
            avg_energy=("energy", "mean"),
            avg_valence=("valence", "mean"),
            avg_acousticness=("acousticness", "mean"),
            explicit_share=("explicit", "mean"),
        )
        .round(3)
        .sort_values("avg_popularity", ascending=False)
    )
    genre_summary.to_csv(out_dir / "genre_audio_summary.csv")

    yearly_summary = (
        df.groupby("release_year")
        .agg(
            tracks=("track_id", "count"),
            avg_popularity=("popularity", "mean"),
            avg_duration_min=("duration_min", "mean"),
            avg_danceability=("danceability", "mean"),
            avg_energy=("energy", "mean"),
        )
        .round(3)
    )
    yearly_summary.to_csv(out_dir / "yearly_audio_trends.csv")

    audio_cols = [
        "popularity", "streams_millions", "danceability", "energy",
        "loudness_db", "acousticness", "instrumentalness", "valence",
        "tempo_bpm", "duration_min",
    ]
    corr_matrix = df[audio_cols].corr().round(4)
    corr_matrix.to_csv(out_dir / "audio_correlations.csv")

    exp_pop = df.loc[df["explicit"], "popularity"]
    clean_pop = df.loc[~df["explicit"], "popularity"]
    t_stat, p_val = stats.ttest_ind(exp_pop, clean_pop, equal_var=False)

    f_stat, anova_p = stats.f_oneway(*[grp["popularity"].values for _, grp in df.groupby("genre")])

    sns.set_theme(style="whitegrid", context="notebook")

    # Chart 1: Genre popularity & danceability profile
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    g_ord = genre_summary.index.tolist()
    sns.barplot(
        data=genre_summary.reset_index(), x="avg_popularity", y="genre",
        hue="genre", palette="viridis", legend=False, ax=axes[0],
    )
    for idx, val in enumerate(genre_summary["avg_popularity"]):
        axes[0].text(val + 0.6, idx, f"{val:.1f}", va="center", fontsize=9, fontweight="bold")
    axes[0].set_xlim(0, genre_summary["avg_popularity"].max() + 10)
    axes[0].set_title("Mean Popularity Score by Genre", fontweight="bold")
    axes[0].set_xlabel("Average Popularity (0–100)")
    axes[0].set_ylabel("")

    sns.boxplot(
        data=df, x="danceability", y="genre", order=g_ord,
        hue="genre", palette="Set2", legend=False, ax=axes[1],
    )
    axes[1].set_title("Danceability Distribution Across Genres", fontweight="bold")
    axes[1].set_xlabel("Danceability (0–1)")
    axes[1].set_ylabel("")
    fig.suptitle("Spotify Genre Performance & Rhythm Fingerprint", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "spotify_genre_audio_profile.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Correlation heatmap + Energy vs Loudness
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=axes[0], cbar_kws={"shrink": 0.8})
    axes[0].set_title("Audio & Popularity Correlation Matrix", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=40)

    sample = df.sample(min(1200, len(df)), random_state=42)
    sns.scatterplot(
        data=sample, x="energy", y="loudness_db", hue="popularity_tier",
        alpha=0.55, s=28, palette="deep", ax=axes[1],
    )
    axes[1].set_title("Energy vs. Loudness (r = {:.2f})".format(corr_matrix.loc["energy", "loudness_db"]), fontweight="bold")
    axes[1].set_xlabel("Energy")
    axes[1].set_ylabel("Loudness (dB)")
    axes[1].legend(title="Popularity Tier", loc="lower right", frameon=True)
    fig.suptitle("Audio Feature Relationships & Acoustic Physics", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "spotify_correlation_drivers.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Yearly track duration decline & explicit popularity lift
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    yr = yearly_summary.reset_index()
    ax1 = axes[0]
    ax1.plot(yr["release_year"], yr["avg_duration_min"], marker="o", color="#2563EB", lw=2.3, label="Avg Duration (min)")
    ax1.set_title("Track Duration & Popularity Shift (2012–2026)", fontweight="bold")
    ax1.set_xlabel("Release Year")
    ax1.set_ylabel("Average Duration (minutes)", color="#2563EB")
    ax1_r = ax1.twinx()
    ax1_r.plot(yr["release_year"], yr["avg_popularity"], marker="s", color="#DC2626", lw=2.0, ls="--", label="Avg Popularity")
    ax1_r.set_ylabel("Average Popularity", color="#DC2626")
    ax1_r.grid(False)

    tier_ct = pd.crosstab(df["explicit"].map({False: "Clean", True: "Explicit"}), df["popularity_tier"], normalize="index") * 100
    tier_ct.plot(kind="bar", stacked=True, color=["#94A3B8", "#3B82F6", "#10B981"], ax=axes[1], edgecolor="white")
    axes[1].set_title(f"Hit-Tier Mix: Explicit vs. Clean (p = {p_val:.2e})", fontweight="bold")
    axes[1].set_xlabel("Lyrics Tag")
    axes[1].set_ylabel("Share of Tracks (%)")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Tier", loc="upper right")
    plt.tight_layout()
    fig.savefig(out_dir / "spotify_popularity_trends.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1] - 2),
        "missing_values": int(df.isna().sum().sum()),
        "mean_popularity": round(float(df["popularity"].mean()), 2),
        "median_streams_millions": round(float(df["streams_millions"].median()), 2),
        "top_genre_by_popularity": str(genre_summary.index[0]),
        "top_genre_popularity": float(genre_summary["avg_popularity"].iloc[0]),
        "explicit_mean_popularity": round(float(exp_pop.mean()), 2),
        "clean_mean_popularity": round(float(clean_pop.mean()), 2),
        "explicit_welch_t": round(float(t_stat), 3),
        "explicit_welch_p": float(p_val),
        "genre_anova_f": round(float(anova_p), 6) if np.isnan(f_stat) else round(float(f_stat), 3),
        "genre_anova_p": float(anova_p),
        "corr_energy_loudness": float(corr_matrix.loc["energy", "loudness_db"]),
        "corr_acoustic_energy": float(corr_matrix.loc["acousticness", "energy"]),
        "corr_danceability_popularity": float(corr_matrix.loc["danceability", "popularity"]),
        "duration_2012_min": float(yearly_summary.loc[2012, "avg_duration_min"]),
        "duration_2026_min": float(yearly_summary.loc[2026, "avg_duration_min"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_analysis(), indent=2))
