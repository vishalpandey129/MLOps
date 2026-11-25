import pandas as pd

NUMERIC = ["cows", "buffaloes", "fodder_price_rs", "temp_c", "vet_visits", "feed_kg"]
TARGET = "litres_per_day"
PASSBOOK = "litres_paid_in_passbook"
GROUP = "village_cluster"
ALL_NUM = NUMERIC + [TARGET, PASSBOOK]

BREED_PREFIX = {"des": "desi", "mix": "mixed", "cro": "crossbred"}
# sirf wo numbers jo In columns ki range mein asambhav hain (99 hata diya)
SENTINELS = [-1, -9, -99, -999, -9999, 999, 9999, 99999]


def load(path):
    return pd.read_csv(path)


def clean_breed(series):
    """Spaces hatao, lowercase karo, dot hatao, phir full naam do."""
    s = series.str.strip().str.lower().str.rstrip(".")
    return s.str[:3].map(BREED_PREFIX)


def check_leaking_column(train, holdout):
    # train mein hai, holdout mein nahi (target ko chhodke)
    missing = [c for c in train.columns if c not in holdout.columns and c != TARGET]
    # typos (x10) correlation bigaadte hain, isliye unhe bahar rakho
    ok = train[TARGET] <= 1000
    best = None
    for col in missing:
        corr = float(train.loc[ok, col].corr(train.loc[ok, TARGET]))
        mae = float((train.loc[ok, col] - train.loc[ok, TARGET]).abs().mean())
        if best is None or abs(corr) > abs(best["corr"]):
            best = {"col": col, "corr": corr, "mae": mae}
    present = best is not None and abs(best["corr"]) > 0.9
    return {
        "present": bool(present),
        "column": best["col"] if present else None,
        "corr_raw": round(best["corr"], 3) if best else None,  # sirf dekhne ke liye
        "mae_raw": round(best["mae"], 2) if best else None,
    }


def check_spelling_variants(train):
    raw_levels = train["breed_mix"].nunique()
    cleaned = clean_breed(train["breed_mix"])
    true_levels = cleaned.nunique()
    return {
        "present": raw_levels > true_levels,
        "column": "breed_mix",
        "true_levels": int(true_levels),
    }


def check_duplicate_rows(train):
    exact = int(train.duplicated().sum())
    without_id = int(train.drop(columns="record_id").duplicated().sum())
    return {
        "present": max(exact, without_id) > 0,
        "count": max(exact, without_id),
        "exact": exact,
        "without_id": without_id,
    }


def check_target_typos(train):
    s = train[TARGET]
    # threshold 1000: normal values 883 tak hain, typo (x10) kam se kam ~1567.
    # 883 aur 1567 ke beech koi value nahi, to 1000 safe hai.
    threshold = 1000
    count = int((s > threshold).sum())
    return {"present": count > 0, "count": count}


def check_unit_mixup(train):
    # median use karte hain, kyunki typos mean ko bigaad dete hain
    med = train.groupby(GROUP)[ALL_NUM].median()
    best = None
    for col in ALL_NUM:
        ratio = med[col].max() / med[col].min()
        if best is None or ratio > best["ratio"]:
            best = {"col": col, "ratio": ratio, "group": med[col].idxmax()}
    present = best["ratio"] > 5  # normal cluster farak 10-20% hota hai
    return {
        "present": bool(present),
        "column": best["col"] if present else None,
        "group_value": best["group"] if present else None,
        "ratio_raw": round(float(best["ratio"]), 2),  # sirf dekhne ke liye
        "factor": None,  # present ho to nazdeeki clean number khud chuno
    }


def check_sentinel_value(train):
    found = []
    for col in ALL_NUM:
        vc = train[col].value_counts()
        for v in SENTINELS:
            if v in vc.index and vc[v] >= 3:
                found.append({"column": col, "value": v, "count": int(vc[v])})
    nans = int(train[ALL_NUM].isna().sum().sum())
    if found:
        top = max(found, key=lambda d: d["count"])
        return {"present": True, **top, "nans": nans}
    return {"present": False, "column": None, "value": None, "count": None, "nans": nans}


def check_stuck_sensor(train):
    # date + record_id se sort, taaki order fix rahe
    d = train.sort_values(["date", "record_id"]).reset_index(drop=True)
    best = None
    for col in NUMERIC:
        run_id = d[col].ne(d[col].shift()).cumsum()
        sizes = d.groupby(run_id)[col].size()
        top = sizes.idxmax()
        n = int(sizes.loc[top])
        if best is None or n > best["n_rows"]:
            rows = d[run_id == top]
            best = {
                "column": col,
                "n_rows": n,
                "value": float(rows[col].iloc[0]),
                "start_date": str(rows["date"].iloc[0]),
                "end_date": str(rows["date"].iloc[-1]),
            }
    # random data mein 10+ barabar rows ki run lagbhag asambhav hai
    present = best["n_rows"] >= 10
    return {"present": bool(present), **best}


def main():
    train = load("data/raw/train.csv")
    holdout = load("data/raw/holdout_features.csv")
    print("leak:", check_leaking_column(train, holdout))
    print("spelling:", check_spelling_variants(train))
    print("unmapped:", clean_breed(train["breed_mix"]).isna().sum())
    print("duplicates:", check_duplicate_rows(train))
    print("typos:", check_target_typos(train))
    print("unit:", check_unit_mixup(train))
    print("sentinel:", check_sentinel_value(train))
    print("stuck:", check_stuck_sensor(train))
    print(train[ALL_NUM].agg(["min", "max"]).T)


if __name__ == "__main__":
    main()