# %% [markdown]
# # 06_cnn1d - 1D CNN on the first 30 packets (outside the course, after Wang et al. 2017)
# Input: for each of the first 30 packets, its size, its direction and the gap since the previous packet. No port.
# Same blocks as 01-05: trained on Dec-Jan, February only confirms. Design note: `journal/06_cnn1d.md`.

# %%
import numpy as np
import pandas as pd
from tensorflow import keras

from cryptoaudit import SEED
from cryptoaudit.data import load_dataset
from cryptoaudit.evaluate import bootstrap_ci, pr_auc, recall_at_fpr, tuning_validation_split
from cryptoaudit.features import DIR, IAT, LEN, make_views
from cryptoaudit.pipeline import logistic_baseline, tuned_models

df, _ = load_dataset()
tune, valid = tuning_validation_split(df)
y_tune, y_valid = tune["y"].to_numpy(), valid["y"].to_numpy()


def sequences(d):
    """30 packets x 3 channels: log size, direction (+1 / -1), log gap. Missing packets are 0."""
    lengths = np.log1p(d[LEN].fillna(0).to_numpy())
    directions = d[DIR].fillna(0).to_numpy()
    gaps = np.log1p(np.clip(d[IAT].fillna(0).to_numpy(), 0, None))
    gaps = np.column_stack([np.zeros(len(d)), gaps])
    return np.stack([lengths, directions, gaps], axis=2).astype("float32")


# %% [markdown]
# ## Early stopping set: the last 20% of the tuning set (in time), without the sessions seen in training

# %%
cut = int(0.8 * len(tune))
train, stop = tune.iloc[:cut], tune.iloc[cut:]
stop = stop[~stop["session"].isin(set(train["session"]))]
X_train, X_stop, X_valid = sequences(train), sequences(stop), sequences(valid)
mean, std = X_train.mean(axis=(0, 1)), X_train.std(axis=(0, 1))
X_train, X_stop, X_valid = (X_train - mean) / std, (X_stop - mean) / std, (X_valid - mean) / std
len(train), len(stop), len(valid)

# %% [markdown]
# ## The network: two convolution + pooling blocks, then a dense layer

# %%
def make_cnn():
    keras.utils.set_random_seed(SEED)
    model = keras.Sequential([
        keras.Input(shape=(30, 3)),
        keras.layers.Conv1D(32, 3, activation="relu"),
        keras.layers.MaxPooling1D(2),
        keras.layers.Conv1D(64, 3, activation="relu"),
        keras.layers.MaxPooling1D(2),
        keras.layers.Flatten(),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    return model


def fit_cnn(X, y):
    model = make_cnn()
    stopper = keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
    model.fit(X, y, epochs=30, batch_size=256, validation_data=(X_stop, stop["y"].to_numpy()),
              callbacks=[stopper], verbose=0)
    return model


cnn = fit_cnn(X_train, train["y"].to_numpy())
cnn.summary()

# %% [markdown]
# ## February: CNN against the baseline and the random forest (same validation flows)

# %%
X_tune_b, X_valid_b = make_views(tune)["behaviour"], make_views(valid)["behaviour"]
X_tune_s, X_valid_s = make_views(tune)["behaviour_seq"], make_views(valid)["behaviour_seq"]
forest = tuned_models(list(X_tune_b.columns), list(X_tune_s.columns))["forest"]
scores = {
    "baseline (logistic regression)": logistic_baseline(C=0.01).fit(X_tune_b, y_tune).predict_proba(X_valid_b)[:, 1],
    "random forest": forest.fit(X_tune_s, y_tune).predict_proba(X_valid_s)[:, 1],
    "1D CNN": cnn.predict(X_valid, verbose=0)[:, 0],
}
rows = {}
for name, score in scores.items():
    low, high = bootstrap_ci(y_valid, score, valid["session"])
    rows[name] = {"Feb PR-AUC [95% CI]": f"{pr_auc(y_valid, score):.4f} [{low:.4f}, {high:.4f}]",
                  "Feb recall@0.1%FPR": round(recall_at_fpr(y_valid, score), 3)}
pd.DataFrame(rows).T

# %% [markdown]
# ## Held-out port 3333 (the port where the forest collapsed in 05)

# %%
keep = ~((train["DST_PORT"] == 3333) & (train["y"] == 1))
cnn_3333 = fit_cnn(X_train[keep.to_numpy()], train["y"][keep].to_numpy())
rows = (valid["y"] == 0) | (valid["DST_PORT"] == 3333)
y, groups = valid["y"][rows], valid["session"][rows]
result = {}
for name, model in {"standard training": cnn, "port 3333 held out": cnn_3333}.items():
    s = model.predict(X_valid[rows.to_numpy()], verbose=0)[:, 0]
    low, high = bootstrap_ci(y, s, groups, metric=recall_at_fpr)
    result[name] = f"{recall_at_fpr(y, s):.3f} [{low:.3f}, {high:.3f}]"
result
