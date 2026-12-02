import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0


def make_model():
    return HistGradientBoostingClassifier(random_state=SEED)


def fairness_stats(p, y, s):
    """DP, EO, PP from part (a). p = predicted probabilities, y = labels, s = sensitive attr."""
    dp = p[s == 1].mean() - p[s == 0].mean()
    eo = p[(s == 1) & (y == 1)].mean() - p[(s == 0) & (y == 1)].mean()
    r = np.abs(y - p)                        # absolute residual
    pp = r[s == 1].mean() - r[s == 0].mean()
    return dp, eo, pp


def report(name, p, y, s):
    acc = ((p >= 0.5).astype(int) == y).mean()
    dp, eo, pp = fairness_stats(p, y, s)
    print(f"  {name:<22s} acc={acc:.4f}   DP={dp:+.4f}   EO={eo:+.4f}   PP={pp:+.4f}")
    return dict(model=name, accuracy=acc, DP=dp, EO=eo, PP=pp)


def proxy_auc(df, cols, target):
    tr, te = train_test_split(df, test_size=0.2, random_state=SEED)
    m = make_model().fit(tr[cols], tr[target])
    return roc_auc_score(te[target], m.predict_proba(te[cols])[:, 1])


def run(df, sens, drop):
    """Train FTU, aware and marginalised classifiers with sensitive attribute `sens`."""
    feats = [c for c in df.columns if c not in ['income', sens] + drop]
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df['income'])
    y, s = test['income'].values, test[sens].values
    print(f"  majority-class baseline accuracy: {max(y.mean(), 1 - y.mean()):.4f}")

    rows = []
    # (b) fairness through unawareness: sensitive attribute is not an input
    ftu = make_model().fit(train[feats], train['income'])
    rows.append(report("FTU  f(x)", ftu.predict_proba(test[feats])[:, 1], y, s))

    # (c) aware model f(x, s) ...
    aware = make_model().fit(train[feats + [sens]], train['income'])
    rows.append(report("aware f(x, true s)", aware.predict_proba(test[feats + [sens]])[:, 1], y, s))

    # ... then marginalise: evaluate every test point at s=0 and at s=1, and average
    preds, logits = [], []
    for v in (0, 1):
        Xv = test[feats + [sens]].copy()
        Xv[sens] = v
        preds.append(aware.predict_proba(Xv)[:, 1])
        logits.append(aware.decision_function(Xv))
    p_inv = np.mean(preds, axis=0)                        # average of probabilities (main)
    rows.append(report("inv  f_inv(x)", p_inv, y, s))
    p_inv_logit = 1 / (1 + np.exp(-np.mean(logits, axis=0)))   # average of logits (check)
    rows.append(report("inv  (logit average)", p_inv_logit, y, s))
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(os.path.join(HERE, "fairness_data.csv"))
    df = df.astype({c: int for c in df.columns if df[c].dtype == bool})
    print(f"data: {df.shape[0]} rows, {df.shape[1]} columns; P(income=1) = {df.income.mean():.3f}")

    # Which features does Z change?  (identifies W in the causal graph)
    corr = df.drop(columns=['income', 'Z']).corrwith(df['Z'])
    print("\nlargest |corr(feature, Z)|:")
    print(corr.reindex(corr.abs().sort_values(ascending=False).index).head(6).round(3).to_string())
    print("\nP(income=1 | Z):", df.groupby('Z').income.mean().round(3).to_dict())
    print("P(income=1 | sex):", df.groupby('sex').income.mean().round(3).to_dict())

    # Proxy check: how well can the sensitive attribute be guessed from the other features?
    # (test AUC: 0.5 = no information, 1.0 = perfectly recoverable)
    race = [c for c in df.columns if c.startswith('race_')]
    P_cols = [c for c in df.columns if c not in ['income', 'Z'] + race]
    print("\nproxy check (test AUC of predicting the sensitive attribute):")
    print(f"  Z   from P only (no race)  : {proxy_auc(df, P_cols, 'Z'):.3f}")
    print(f"  Z   from W = race only     : {proxy_auc(df, race, 'Z'):.3f}")
    non_sex = [c for c in df.columns if c not in ['income', 'Z', 'sex']]
    print(f"  sex from all other features: {proxy_auc(df, non_sex, 'sex'):.3f}")

    print("\n=== (b)+(c): sensitive attribute = Z ===")
    res_z = run(df, sens='Z', drop=[])
    print("\n=== (e): sensitive attribute = sex (Z dropped) ===")
    res_sex = run(df, sens='sex', drop=['Z'])

    res_z.insert(0, 'sensitive', 'Z')
    res_sex.insert(0, 'sensitive', 'sex')
    pd.concat([res_z, res_sex]).round(4).to_csv(os.path.join(HERE, "p3_results.csv"), index=False)


if __name__ == "__main__":
    main()
