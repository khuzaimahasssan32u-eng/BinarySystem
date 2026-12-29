"""Simulate 2500 binaries, store them in SQLite, train the AI on 70 %, test on 30 %.
Run once:  python train.py"""
import sqlite3, pickle
from multiprocessing import Pool
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from simulator import random_system, observe, eclipse_depths
from features import extract_features

TARGETS = {"temp_ratio": "Temperature ratio", "radius_ratio": "Radius ratio", "tilt": "Tilt (deg)"}

def true_values(s):
    """Always written as cooler star / hotter star."""
    cool_is_2 = s.t2_k <= s.t1_k
    return {"temp_ratio": min(s.t1_k, s.t2_k) / max(s.t1_k, s.t2_k),
            "radius_ratio": s.r2_rsun / s.r1_rsun if cool_is_2 else s.r1_rsun / s.r2_rsun,
            "tilt": s.incl_deg}

def make_one(seed):
    rng = np.random.default_rng(seed)
    noise = float(10 ** rng.uniform(np.log10(0.0005), np.log10(0.02)))
    days = float(rng.choice([5, 10, 20, 30, 45]))
    while True:                                   # keep only visible eclipses
        s = random_system(rng)
        if eclipse_depths(s)[0] > max(0.01, 2 * noise):
            break
    t, f = observe(s, days, 30, noise, rng.uniform(0, s.period_days), rng=rng)
    truth = {**s.as_dict(), "true_period": s.period_days, "days": days, **true_values(s)}
    return truth, extract_features(t, f)

def fit(X, y):
    net = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=0.01, max_iter=600,
                        early_stopping=True, random_state=0))
    return net.fit(X, y)

def main(n=2500):
    print(f"Simulating {n} binary systems...")
    with Pool() as pool:
        rows = pool.map(make_one, range(n), chunksize=10)
    truth = pd.DataFrame([r[0] for r in rows])
    X = pd.DataFrame([r[1] for r in rows])
    X["days"] = truth["days"]

    tr, te = train_test_split(np.arange(n), test_size=0.30, random_state=1)
    models, results = {}, pd.DataFrame({"system_id": te})
    print(f"\nTrained on {len(tr)}, tested on {len(te)}")
    scores = []
    for key, label in TARGETS.items():
        y = truth[key].to_numpy()
        # AI 1 estimates the value
        est_model = fit(X.iloc[tr], y[tr])
        # AI 2 learns how wrong AI 1 tends to be, using errors on unseen data
        miss = np.abs(y[tr] - cross_val_predict(fit(X.iloc[tr], y[tr]), X.iloc[tr], y[tr], cv=5))
        err_model = fit(X.iloc[tr], miss)
        floor = 0.25 * miss.mean()
        guess = np.maximum(cross_val_predict(err_model, X.iloc[tr], miss, cv=5), floor)
        scale = float(np.quantile(miss / guess, 0.90))     # makes the band 90 % reliable
        models[key] = (est_model, err_model, floor, scale)

        pred = est_model.predict(X.iloc[te])
        band = scale * np.maximum(err_model.predict(X.iloc[te]), floor)
        # baselines: simpler methods the neural network has to beat
        linear = LinearRegression().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        average = np.full(len(te), y[tr].mean())          # always guess the average
        scores.append({"quantity": label,
                       "guess_average": np.abs(average - y[te]).mean(),
                       "linear_regression": np.abs(linear - y[te]).mean(),
                       "neural_network": np.abs(pred - y[te]).mean()})
        results[f"{key}_true"], results[f"{key}_ai"], results[f"{key}_band"] = y[te], pred, band
        print(f"{label:18s} average error {np.abs(pred - y[te]).mean():.3f}   "
              f"true value inside AI's band: {np.mean(np.abs(pred - y[te]) <= band):.0%}")
    phys = np.abs(X["physics_temp_ratio"] - truth["temp_ratio"]).iloc[te].mean()
    print(f"(Physics formula alone, temperature ratio error: {phys:.3f})")

    scores = pd.DataFrame(scores)
    print("\nAverage error of each method (lower is better)")
    print(scores.round(3).to_string(index=False))

    with sqlite3.connect("binary_stars.db") as db:
        truth.to_sql("true_values", db, if_exists="replace", index_label="system_id")
        X.to_sql("measurements", db, if_exists="replace", index_label="system_id")
        scores.to_sql("model_comparison", db, if_exists="replace", index=False)
        results.to_sql("test_results", db, if_exists="replace", index=False)
    with open("model.pkl", "wb") as fh:
        pickle.dump(models, fh)
    print("\nSaved binary_stars.db and model.pkl")

if __name__ == "__main__":
    main()
