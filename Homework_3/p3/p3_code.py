import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold

# ---------------- settings ----------------#
SEED = 0
TREE_COUNTS = [1, 10, 100, 300, 1000]   # the models the question asks for
MAX_TREES = max(TREE_COUNTS)
CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=SEED)

os.makedirs("figures", exist_ok=True)


# ---------------- helper functions ----------------#
def load_data(path):
    """Return features X and 0/1 labels y (the label is the first column)."""
    data = pd.read_csv(path, header=None).to_numpy()
    y = data[:, 0].astype(int)
    X = data[:, 1:]
    return X, y


def accuracy_and_logloss_per_tree(model, X, y):
    """Accuracy and log-loss of the model after 1, 2, ..., MAX_TREES trees.

    staged_predict_proba gives the predictions using only the first m trees,
    which is the same as refitting with n_estimators=m, but much faster.
    """
    accuracy, logloss = [], []
    for proba in model.staged_predict_proba(X):
        p = np.clip(proba[:, 1], 1e-15, 1 - 1e-15)   # P(y = 1), clipped to avoid log(0)
        accuracy.append(np.mean((p > 0.5) == y))
        logloss.append(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return np.array(accuracy), np.array(logloss)


def run_experiment(X, y):
    """Cross-validate boosting (1..MAX_TREES trees) and a logistic-regression baseline."""
    train_acc, test_acc, train_loss, test_loss, logreg_acc = [], [], [], [], []

    for train, test in CV.split(X, y):
        boost = GradientBoostingClassifier(n_estimators=MAX_TREES, random_state=SEED)
        boost.fit(X[train], y[train])

        acc, loss = accuracy_and_logloss_per_tree(boost, X[train], y[train])
        train_acc.append(acc)
        train_loss.append(loss)

        acc, loss = accuracy_and_logloss_per_tree(boost, X[test], y[test])
        test_acc.append(acc)
        test_loss.append(loss)

        logreg = LogisticRegression(max_iter=1000).fit(X[train], y[train])
        logreg_acc.append(logreg.score(X[test], y[test]))

    # average over the 20 folds -> one curve per quantity (index m-1 = m trees)
    return {
        "train_acc": np.mean(train_acc, axis=0),
        "test_acc": np.mean(test_acc, axis=0),
        "test_acc_se": np.std(test_acc, axis=0) / np.sqrt(len(test_acc)),
        "train_loss": np.mean(train_loss, axis=0),
        "test_loss": np.mean(test_loss, axis=0),
        "logreg_acc": np.mean(logreg_acc),
    }


def print_results(name, r):
    print(f"\n=== {name} ===")
    print(f"logistic regression test accuracy: {r['logreg_acc']:.3f}")
    print(f"{'trees':>6} {'train acc':>10} {'test acc':>9} {'train logloss':>14} {'test logloss':>13}")
    for m in TREE_COUNTS:
        i = m - 1
        print(f"{m:>6} {r['train_acc'][i]:>10.3f} {r['test_acc'][i]:>9.3f}"
              f" {r['train_loss'][i]:>14.3f} {r['test_loss'][i]:>13.3f}")
    best_acc = np.argmax(r["test_acc"]) + 1
    best_loss = np.argmin(r["test_loss"]) + 1
    print(f"best test accuracy {r['test_acc'][best_acc - 1]:.3f} at {best_acc} trees;"
          f" lowest test log-loss at {best_loss} trees")


def plot_results(name, r, filename):
    """Accuracy (left) and log-loss (right) vs. number of trees, log x-axis."""
    trees = np.arange(1, MAX_TREES + 1)
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(11, 4))

    ax_acc.plot(trees, r["train_acc"], label="train")
    ax_acc.plot(trees, r["test_acc"], label="test (CV)")
    ax_acc.fill_between(trees, r["test_acc"] - r["test_acc_se"],
                        r["test_acc"] + r["test_acc_se"], alpha=0.25)
    ax_acc.axhline(r["logreg_acc"], color="gray", ls="--", lw=1,
                   label="logistic regression (test)")
    ax_acc.set(title=f"{name}: accuracy", ylabel="accuracy", ylim=(0.5, 1.02))

    ax_loss.plot(trees, r["train_loss"], label="train")
    ax_loss.plot(trees, r["test_loss"], label="test (CV)")
    ax_loss.set(title=f"{name}: log-loss", ylabel="log-loss")

    for ax in (ax_acc, ax_loss):
        ax.set_xscale("log")
        ax.set_xlabel("number of trees")
        for m in TREE_COUNTS:                      # mark 1, 10, 100, 300, 1000
            ax.axvline(m, color="k", alpha=0.08)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


# ---------------- part (a): dset0 ----------------#
X0, y0 = load_data("p3/dset0-1.csv")
results0 = run_experiment(X0, y0)
print_results("(a) dset0", results0)
plot_results("dset0", results0, "figures/p3a_dset0.png")


# ---------------- part (b): dset1 ----------------#
X1, y1 = load_data("p3/dset1-1.csv")
results1 = run_experiment(X1, y1)
print_results("(b) dset1", results1)
plot_results("dset1", results1, "figures/p3b_dset1.png")
