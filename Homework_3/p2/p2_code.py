import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------- settings ----------------#
SEED = 0
DATA = "p2/winequality-white.csv"

GRIDS = {
    "KNN": (
        lambda **p: make_pipeline(StandardScaler(), KNeighborsRegressor(**p)),
        {
            "n_neighbors": list(range(1, 101)),        # 100 values
            "weights": ["uniform", "distance"],         # 2
            "p": [1, 1.5, 2],                           # Minkowski power: 3
        },                                              # 600 settings
    ),
    "RandomForest": (
        lambda **p: RandomForestRegressor(random_state=SEED, **p),
        {
            "n_estimators": [50, 150],                              # 2
            "max_depth": [4, 6, 8, 10, 12, 15, 20, None],           # 8
            "max_features": [1, 2, 3, 4, 6, 8, 11],                 # 7
            "min_samples_leaf": [1, 2, 4, 8, 16],                   # 5
        },                                                          # 560 settings
    ),
}

os.makedirs("figures", exist_ok=True)


# ---------------- helper functions ----------------#
def mse(model, X, y):
    return np.mean((model.predict(X) - y) ** 2)


def fit_and_score(make_model, params, splits):
    """Fit one grid point on train; return its validation and test MSE."""
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = splits
    model = make_model(**params).fit(X_tr, y_tr)
    return mse(model, X_va, y_va), mse(model, X_te, y_te)


# ---------------- main ----------------#
data = pd.read_csv(DATA, sep=None, engine="python")   # handles ',' or ';'
X = data.iloc[:, :-1].to_numpy()
y = data.iloc[:, -1].to_numpy(dtype=float)

X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, train_size=0.7, random_state=SEED)
X_va, X_te, y_va, y_te = train_test_split(X_rest, y_rest, train_size=1 / 3, random_state=SEED)
splits = ((X_tr, y_tr), (X_va, y_va), (X_te, y_te))
print(f"n = {len(y)}: train {len(y_tr)}, validation {len(y_va)}, test {len(y_te)}")
print(f"Baseline (predict train mean): val MSE {np.mean((y_va - y_tr.mean())**2):.3f}, "
      f"test MSE {np.mean((y_te - y_tr.mean())**2):.3f}\n")

# Test MSE is computed for every grid point only to study val vs. test afterwards;
# it is never used to choose the model.
results = {}
for name, (make_model, grid) in GRIDS.items():
    grid = list(ParameterGrid(grid))
    t0 = time.time()
    scores = Parallel(n_jobs=-1)(delayed(fit_and_score)(make_model, p, splits) for p in grid)
    val, test = np.array(scores).T
    best = int(np.argmin(val))
    results[name] = (val, test)
    print(f"{name}: {len(grid)} settings ({time.time() - t0:.0f}s)")
    print(f"  best params     : {grid[best]}")
    print(f"  validation MSE  : {val[best]:.3f}")
    print(f"  test MSE        : {test[best]:.3f}   (gap test - val = {test[best] - val[best]:+.3f})")
    print(f"  oracle test MSE : {test.min():.3f}   (best possible test MSE in the grid)")
    print(f"  corr(val, test) over grid: {np.corrcoef(val, test)[0, 1]:.3f}")
    print(f"  mean over grid  : val {val.mean():.3f}, test {test.mean():.3f}\n")

# ---------------- figure ----------------#
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (name, (val, test)) in zip(axes, results.items()):
    best = np.argmin(val)
    ax.scatter(val, test, s=8, alpha=0.4, label="grid settings")
    ax.scatter(val[best], test[best], s=80, c="C3", marker="*", label="selected (min val MSE)")
    lo, hi = min(val.min(), test.min()), max(val.max(), test.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="test = val")
    ax.set(title=name, xlabel="validation MSE", ylabel="test MSE")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/p2c_val_vs_test.png", dpi=150)
print("saved figures/p2c_val_vs_test.png")
