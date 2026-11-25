import os
import joblib
import pandas as pd


def test_model_joblib_exists_and_predicts():
    model_path = "models/model.joblib"
    assert os.path.exists(model_path), f"{model_path} must exist"

    model = joblib.load(model_path)

    sample = pd.DataFrame(
        [
            {
                "cows": 120,
                "buffaloes": 60,
                "fodder_price_rs": 22.5,
                "temp_c": 31.0,
                "vet_visits": 3,
                "feed_kg": 1800,
                "breed_mix": "desi",
                "village_cluster": "Cluster B",
            },
            {
                "cows": 80,
                "buffaloes": 40,
                "fodder_price_rs": 18.0,
                "temp_c": 25.0,
                "vet_visits": 5,
                "feed_kg": 2200,
                "breed_mix": "crossbred",
                "village_cluster": "Cluster A",
            },
        ]
    )

    preds = model.predict(sample)
    assert len(preds) == 2
    for p in preds:
        assert isinstance(float(p), float)
        assert p > 0, "Predicted litres_per_day should be positive"
