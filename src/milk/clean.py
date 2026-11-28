import pandas as pd

NUMERIC_FEATURES = [
    "cows",
    "buffaloes",
    "fodder_price_rs",
    "temp_c",
    "vet_visits",
    "feed_kg",
]
CATEGORICAL_FEATURES = ["breed_mix", "village_cluster"]
GROUP_COL = "village_cluster"
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "litres_per_day"
LEAKING = "litres_paid_in_passbook"

BREED_MAPPING = {
    "des": "desi",
    "mix": "mixed",
    "cro": "crossbred",
}


def clean_breed_mix(series: pd.Series) -> pd.Series:
    """Normalize breed_mix strings to desi, mixed, or crossbred."""
    s = series.astype(str).str.strip().str.lower().str.rstrip(".")
    return s.str[:3].map(BREED_MAPPING)


def fix_target_typos(df: pd.DataFrame, target_col: str = TARGET) -> pd.DataFrame:
    """Correct target values typed with an extra zero (10x too big)."""
    df = df.copy()
    if target_col in df.columns:
        mask = df[target_col] > 1000
        df.loc[mask, target_col] = df.loc[mask, target_col] / 10.0
    return df


def clean_dataframe(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """Clean the input dataframe according to Stage 1 data issue findings."""
    cleaned = df.copy()

    # 1. Clean spelling variants in breed_mix
    if "breed_mix" in cleaned.columns:
        cleaned["breed_mix"] = clean_breed_mix(cleaned["breed_mix"])

    # 2. Fix target typos if present
    if is_training and TARGET in cleaned.columns:
        cleaned = fix_target_typos(cleaned, TARGET)

    # 3. Drop leaking column if present
    if LEAKING in cleaned.columns:
        cleaned = cleaned.drop(columns=[LEAKING])

    return cleaned


def get_feature_matrix_and_target(df: pd.DataFrame):
    """Clean and extract X (features) and y (target)."""
    cleaned = clean_dataframe(df, is_training=True)
    X = cleaned[FEATURES]
    y = cleaned[TARGET]
    return X, y
