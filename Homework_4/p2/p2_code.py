import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
RANDOM_SEED = 42
N_SPLITS = 10
N_BOOT = int(os.environ.get("N_BOOT", 200))
np.random.seed(RANDOM_SEED)


# ---------------------------------------------------------------- 1. data
def load_lalonde():
    cols = ['treatment', 'age', 'education', 'black', 'hispanic', 'married',
            'nodegree', 'RE74', 'RE75', 'RE78']
    read = lambda f: pd.read_csv(os.path.join(HERE, f), header=None, sep=r"\s\s",
                                 names=cols, engine='python')
    df = pd.concat([read('psid_controls.txt'), read('nswre74_treated.txt')]).reset_index(drop=True)
    df = df.drop(columns=['nodegree'])
    df['pos74'] = (df['RE74'] > 0).astype(int)
    df['pos75'] = (df['RE75'] > 0).astype(int)
    df['treatment'] = df['treatment'].astype(int)
    X = df.drop(columns=['RE78', 'treatment'])   # confounders
    A = df['treatment']                          # treatment: job training (1) or not (0)
    Y = df['RE78']                 ß              # outcome: earnings in 1978
    return X, A, Y


# ---------------------------------------------------------------- models (same as notebook)
def make_Q_model():
    return RandomForestRegressor(random_state=RANDOM_SEED, n_estimators=500,
                                 max_depth=None, n_jobs=-1)


def make_g_model():
    return RandomForestClassifier(n_estimators=100, max_depth=5,
                                  random_state=RANDOM_SEED, n_jobs=-1)


# ---------------------------------------------------------------- 2. cross-fitting
def crossfit_outcome(X, A, Y, seed=RANDOM_SEED):
    """For every unit i, predict Q(0, x_i) and Q(1, x_i) with a model that did NOT see unit i."""
    XA = X.copy()
    XA['A'] = A.values
    X0, X1 = XA.copy(), XA.copy()
    X0['A'], X1['A'] = 0, 1
    Q0, Q1 = np.empty(len(Y)), np.empty(len(Y))
    for tr, te in KFold(N_SPLITS, shuffle=True, random_state=seed).split(XA):
        q = make_Q_model().fit(XA.iloc[tr], Y.iloc[tr])
        Q0[te] = q.predict(X0.iloc[te])
        Q1[te] = q.predict(X1.iloc[te])
    return Q0, Q1


def crossfit_propensity(X, A, seed=RANDOM_SEED):
    g = np.empty(len(A))
    for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed).split(X, A):
        m = make_g_model().fit(X.iloc[tr], A.iloc[tr])
        g[te] = m.predict_proba(X.iloc[te])[:, 1]
    return g


# ---------------------------------------------------------------- 3. estimators
def att_plugin(Q0, Q1, A):
    """(b) Plug-in ATT: average of Q(1,x) - Q(0,x) over the treated units only."""
    t = (A == 1)
    return np.mean(Q1[t] - Q0[t])


def att_plugin_observed(Q0, A, Y):
    """Variant: for treated units Y_i is already observed, so use Y_i in place of Q(1,x_i)."""
    t = (A == 1)
    return np.mean(Y[t] - Q0[t])


def att_aiptw(Q0, g, A, Y):
    """Notebook's double-ML ATT estimator (copied), with its normal-approximation std. error."""
    p = A.mean()
    tau = (A * (Y - Q0) - (1 - A) * (g / (1 - g)) * (Y - Q0)).mean() / p
    scores = (A * (Y - Q0) - (1 - A) * (g / (1 - g)) * (Y - Q0) - tau * A) / p
    return tau, np.std(scores) / np.sqrt(len(Y))


def main():
    X, A, Y = load_lalonde()
    print(f"n = {len(Y)} units: {A.sum()} treated, {(A == 0).sum()} control")

    # ---- (c) point estimates
    Q0, Q1 = crossfit_outcome(X, A, Y)
    g = crossfit_propensity(X, A)
    a, y = A.values, Y.values

    tau_pi = att_plugin(Q0, Q1, a)
    tau_obs = att_plugin_observed(Q0, a, y)
    tau_dml, se_dml = att_aiptw(Q0, g, a, y)
    print("\n(c) ATT point estimates")
    print(f"  plug-in  mean_treated[Q1 - Q0]     : {tau_pi:10.1f}")
    print(f"  plug-in variant mean_treated[Y - Q0]: {tau_obs:10.1f}")
    print(f"  notebook AIPTW (double ML)          : {tau_dml:10.1f}  "
          f"95% CI [{tau_dml - 1.96 * se_dml:.1f}, {tau_dml + 1.96 * se_dml:.1f}]")
    print(f"  naive difference in means           : {y[a == 1].mean() - y[a == 0].mean():10.1f}")
    print(f"  propensity of treated units: median {np.median(g[a == 1]):.3f}, "
          f"share > 0.9: {(g[a == 1] > 0.9).mean():.2f}")

    # ---- (d) bootstrap
    rng = np.random.default_rng(RANDOM_SEED)
    boots = []
    t0 = time.time()
    for b in range(N_BOOT):
        idx = rng.integers(0, len(Y), len(Y))           # resample units with replacement
        Xb, Ab, Yb = (v.iloc[idx].reset_index(drop=True) for v in (X, A, Y))
        q0, q1 = crossfit_outcome(Xb, Ab, Yb, seed=b)
        boots.append(att_plugin(q0, q1, Ab.values))
        if (b + 1) % 20 == 0:
            print(f"  bootstrap {b + 1}/{N_BOOT}  ({time.time() - t0:.0f}s)")
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\n(d) Bootstrap ({N_BOOT} resamples) for plug-in ATT")
    print(f"  95% percentile CI: [{lo:.1f}, {hi:.1f}]   width {hi - lo:.1f}")
    print(f"  bootstrap std. error: {boots.std(ddof=1):.1f}")
    print(f"  notebook AIPTW CI width: {2 * 1.96 * se_dml:.1f}")
    np.save(os.path.join(HERE, "bootstrap_att.npy"), boots)


if __name__ == "__main__":
    main()