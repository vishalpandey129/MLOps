import pandas as pd
from src.milk.clean import (
    clean_breed_mix,
    fix_target_typos,
    clean_dataframe,
    LEAKING,
    TARGET,
)


def test_clean_breed_mix_normalizes_variants():
    raw_series = pd.Series(
        [
            " desi ",
            "Desi",
            "des.",
            "DESI",
            "mixed",
            "Mixed ",
            "MIXED",
            "mix.",
            "crossbred",
            "Crossbred ",
            "CROSSBRED",
            "cro.",
        ]
    )
    cleaned = clean_breed_mix(raw_series)
    expected = [
        "desi",
        "desi",
        "desi",
        "desi",
        "mixed",
        "mixed",
        "mixed",
        "mixed",
        "crossbred",
        "crossbred",
        "crossbred",
        "crossbred",
    ]
    assert list(cleaned) == expected


def test_fix_target_typos_divides_by_ten():
    df = pd.DataFrame(
        {
            TARGET: [544.5, 5445.0, 746.9, 7469.0, 156.7, 1567.0],
        }
    )
    fixed = fix_target_typos(df)
    expected = [544.5, 544.5, 746.9, 746.9, 156.7, 156.7]
    assert list(fixed[TARGET]) == expected


def test_clean_dataframe_drops_leaking_column():
    df = pd.DataFrame(
        {
            "cows": [50, 100],
            "buffaloes": [20, 30],
            "fodder_price_rs": [20.0, 25.0],
            "temp_c": [30.0, 28.0],
            "vet_visits": [2, 4],
            "feed_kg": [1500, 2000],
            "breed_mix": ["Desi ", "mix."],
            "village_cluster": ["Cluster A", "Cluster B"],
            LEAKING: [500.0, 600.0],
            TARGET: [505.0, 602.0],
        }
    )
    cleaned = clean_dataframe(df, is_training=True)
    assert LEAKING not in cleaned.columns
    assert list(cleaned["breed_mix"]) == ["desi", "mixed"]
