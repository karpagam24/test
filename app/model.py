from pathlib import Path
import json, joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.dummy import DummyClassifier
from .config import MODEL_DIR
from .features import feature_columns

CLASSES = {0: 'DOWN', 1: 'SIDEWAYS', 2: 'UP'}


def _make_pipe(estimator):
    return Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('model', estimator),
    ])


def _clf_estimator():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=42)


def _reg_estimator():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=42)


def _data(df, asset, horizon):
    cols = feature_columns(df)
    target = f'{asset}_y{horizon}'
    ret = f'{asset}_ret_future{horizon}'
    z = df.dropna(subset=[target, ret]).copy()
    X = z[cols].replace([float('inf'), float('-inf')], None)
    y = z[target].astype(int)
    r = z[ret].astype(float)
    return X, y, r, cols


def _walk_forward_accuracy(X, y, n_splits=4):
    """Average out-of-sample accuracy across several forward-chaining folds,
    compared against a majority-class baseline. A single 80/20 holdout accuracy
    can look deceptively good/bad depending on which slice of history it lands
    on; averaging several folds gives a more honest read on skill, and the
    baseline comparison flags when the model is basically just predicting the
    majority class (common when SIDEWAYS dominates near the +-0.3% threshold).
    """
    n = len(X)
    if n < (n_splits + 1) * 30:
        return None
    tscv = TimeSeriesSplit(n_splits=n_splits)
    accs, baseline_accs = [], []
    for train_idx, test_idx in tscv.split(X):
        if len(train_idx) < 30 or len(test_idx) < 5:
            continue
        pipe = _make_pipe(_clf_estimator())
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = pipe.predict(X.iloc[test_idx])
        accs.append(accuracy_score(y.iloc[test_idx], pred))
        base = DummyClassifier(strategy='most_frequent').fit(X.iloc[train_idx], y.iloc[train_idx])
        baseline_accs.append(accuracy_score(y.iloc[test_idx], base.predict(X.iloc[test_idx])))
    if not accs:
        return None
    return {'folds': len(accs), 'mean_accuracy': float(np.mean(accs)), 'baseline_accuracy': float(np.mean(baseline_accs))}


def train_classifier(df, asset, horizon):
    X, y, _, cols = _data(df, asset, horizon)
    split = int(len(X) * .8)
    if split < 50 or len(X) - split < 10:
        raise ValueError(f'Not enough rows for {asset} {horizon}-day model: {len(X)}')
    pipe = _make_pipe(_clf_estimator())
    pipe.fit(X.iloc[:split], y.iloc[:split])
    pred = pipe.predict(X.iloc[split:])
    holdout_acc = accuracy_score(y.iloc[split:], pred)
    wf = _walk_forward_accuracy(X, y)
    # Refit on the full dataset for the model that actually ships/predicts, so
    # the deployed model isn't left blind to the most recent 20% of history.
    final_pipe = _make_pipe(_clf_estimator())
    final_pipe.fit(X, y)
    path = MODEL_DIR / f'{asset}_clf_{horizon}.joblib'
    joblib.dump({'model': final_pipe, 'features': cols, 'asset': asset, 'horizon': horizon}, path)
    meta = {
        'asset': asset, 'horizon': horizon, 'rows': len(X),
        'holdout_accuracy': float(holdout_acc),
        'walk_forward': wf,
        'model': str(path),
    }
    (MODEL_DIR / f'{asset}_clf_{horizon}.json').write_text(json.dumps(meta, indent=2))
    return meta


def train_regressor(df, asset, horizon):
    X, _, r, cols = _data(df, asset, horizon)
    pipe = _make_pipe(_reg_estimator())
    pipe.fit(X, r)
    path = MODEL_DIR / f'{asset}_reg_{horizon}.joblib'
    joblib.dump({'model': pipe, 'features': cols, 'asset': asset, 'horizon': horizon}, path)
    return {'asset': asset, 'horizon': horizon, 'rows': len(X), 'model': str(path)}


def train_one(df, asset, horizon):
    return {'classifier': train_classifier(df, asset, horizon), 'regressor': train_regressor(df, asset, horizon)}


def load_pair(asset, horizon):
    return joblib.load(MODEL_DIR / f'{asset}_clf_{horizon}.joblib'), joblib.load(MODEL_DIR / f'{asset}_reg_{horizon}.joblib')


def load_meta(asset, horizon):
    p = MODEL_DIR / f'{asset}_clf_{horizon}.json'
    if not p.exists():
        return None
    return json.loads(p.read_text())


def predict_pair(df, asset, horizon):
    clf, reg = load_pair(asset, horizon)
    row = df[clf['features']].iloc[[-1]].replace([float('inf'), float('-inf')], None)
    p = clf['model'].predict_proba(row)[0]
    classes = clf['model'].classes_
    probs = {'DOWN': 0.0, 'SIDEWAYS': 0.0, 'UP': 0.0}
    for c, v in zip(classes, p):
        probs[CLASSES[int(c)]] = float(v)
    return {
        'bias': CLASSES[int(clf['model'].predict(row)[0])],
        'probabilities': probs,
        'expected_return': float(reg['model'].predict(row)[0]),
    }
