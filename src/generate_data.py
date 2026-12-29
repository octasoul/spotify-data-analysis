from pathlib import Path
import numpy as np
import pandas as pd


def generate_spotify_dataset(n_rows: int = 3500, seed: int = 101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    genres = ["Pop", "Hip-Hop", "Electronic", "Rock", "R&B", "Latin", "Indie", "Lo-Fi"]
    genre_probs = [0.22, 0.18, 0.14, 0.12, 0.10, 0.10, 0.08, 0.06]
    chosen_genres = rng.choice(genres, size=n_rows, p=genre_probs)

    # Genre audio baselines: (dance, energy, valence, acoustic, speech, inst, tempo, pop_shift, explicit_p)
    profiles = {
        "Pop":        (0.68, 0.70, 0.58, 0.22, 0.07, 0.02, 118, 12, 0.22),
        "Hip-Hop":    (0.76, 0.67, 0.51, 0.18, 0.24, 0.02, 98,  10, 0.74),
        "Electronic": (0.71, 0.84, 0.49, 0.08, 0.06, 0.34, 126, 6,  0.14),
        "Rock":       (0.51, 0.79, 0.48, 0.17, 0.06, 0.09, 124, 5,  0.18),
        "R&B":        (0.66, 0.54, 0.45, 0.36, 0.11, 0.03, 96,  7,  0.34),
        "Latin":      (0.78, 0.76, 0.73, 0.24, 0.10, 0.02, 106, 11, 0.31),
        "Indie":      (0.57, 0.58, 0.47, 0.44, 0.05, 0.15, 114, 2,  0.11),
        "Lo-Fi":      (0.63, 0.34, 0.38, 0.72, 0.04, 0.78, 84,  -2, 0.02),
    }

    rows = []
    years = rng.integers(2012, 2027, size=n_rows)
    adjs = ["Midnight", "Neon", "Golden", "Electric", "Velvet", "Broken", "Summer", "Silent", "Echo", "Wild"]
    nouns = ["Horizon", "Dreams", "Pulse", "Skyline", "Mirage", "Lights", "Echoes", "Wave", "Memory", "Night"]
    artists_pool = [f"Artist_{i:03d}" for i in range(1, 221)]

    for i in range(n_rows):
        g = str(chosen_genres[i])
        dc_m, en_m, va_m, ac_m, sp_m, in_m, tp_m, pop_s, exp_p = profiles[g]
        dance = float(np.clip(rng.normal(dc_m, 0.11), 0.12, 0.98))
        energy = float(np.clip(rng.normal(en_m, 0.13), 0.08, 0.99))
        valence = float(np.clip(rng.normal(va_m + 0.18 * (dance - dc_m), 0.16), 0.04, 0.98))
        acoustic = float(np.clip(rng.normal(ac_m - 0.35 * (energy - en_m), 0.16), 0.005, 0.98))
        speech = float(np.clip(rng.normal(sp_m, 0.05), 0.02, 0.65))
        instr = float(np.clip(rng.normal(in_m, 0.12), 0.0, 0.96))
        liveness = float(np.clip(rng.beta(1.8, 8.0), 0.03, 0.85))
        loudness = float(np.clip(-15.5 + 11.2 * energy - 3.5 * acoustic + rng.normal(0, 1.4), -28.0, -1.5))
        tempo = float(np.clip(rng.normal(tp_m, 14.0), 62.0, 188.0))
        duration_ms = int(np.clip(rng.normal(208000 - 1900 * (years[i] - 2012), 34000), 95000, 390000))
        explicit = bool(rng.random() < exp_p)

        yr_boost = 0.9 * (years[i] - 2012)
        raw_pop = (
            32
            + pop_s
            + 18 * dance
            + 10 * energy
            - 11 * instr
            + 3.5 * explicit
            + yr_boost
            + rng.normal(0, 11.5)
        )
        popularity = int(np.clip(round(raw_pop), 5, 100))
        streams_m = round(float(np.exp(0.068 * popularity - 1.4 + rng.normal(0, 0.45))), 2)

        rows.append({
            "track_id": f"TRK_{i+1:05d}",
            "track_name": f"{rng.choice(adjs)} {rng.choice(nouns)} {i+1}",
            "artist": str(rng.choice(artists_pool)),
            "genre": g,
            "release_year": int(years[i]),
            "explicit": explicit,
            "duration_ms": duration_ms,
            "danceability": round(dance, 4),
            "energy": round(energy, 4),
            "loudness_db": round(loudness, 2),
            "speechiness": round(speech, 4),
            "acousticness": round(acoustic, 4),
            "instrumentalness": round(instr, 4),
            "liveness": round(liveness, 4),
            "valence": round(valence, 4),
            "tempo_bpm": round(tempo, 1),
            "popularity": popularity,
            "streams_millions": streams_m,
        })

    return pd.DataFrame(rows)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = root / "data" / "spotify_tracks.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_spotify_dataset()
    df.to_csv(out, index=False)
    print(f"Generated {out} with shape {df.shape}")


if __name__ == "__main__":
    main()
