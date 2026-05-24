from __future__ import annotations


"""        
=== System Information ===
Python version                 3.11.13        
macOS Apple                    Tahos 
Apple                          M1
"""



"""
bash

pip uninstall -y keras keras-core keras-tuner tensorflow tensorflow-macos tensorflow-metal
pip install tensorflow-macos keras
python3 -c "from keras.models import Sequential; print('✅ Radi!')"
"""



# ===== v2 nadogradnja (multi-label BiLSTM/GRU, BEST+FINAL, ensembl) =====

"""
loto_keras3D_LSTM_v2.py — Loto 7/39 predikcija sa 3D sekvencama (LSTM/GRU)

  • Nema pozicionog regresora sa 7 linearnih izlaza.
  • Cilj je multi-label vektor od 39 sigmoid izlaza (brojevi 1..39).
  • Ulaz je prava 3D sekvenca: (look_back, 44)
      - 39 multi-hot brojeva po kolu
      - 5 statistika kola: suma, neparni, niski, raspon, prosečan gap
  • Vremenski split: train -> val -> back-test, bez shuffle.
  • Dva modela: BiLSTM i GRU, plus ENSEMBLE.
  • Čuvaju se BEST i FINAL težine bez prekidanja treninga.
  • Ispisuje 6 kombinacija:
      BiLSTM_best, BiLSTM_final, GRU_best, GRU_final,
      ENSEMBLE_best, ENSEMBLE_final.
  • Back-test metrike: hits/7, hit%, AUC, LRAP.
  • Predikcija sledećeg kola koristi poslednjih LOOK_BACK kola iz CSV-a.
  • Potpun deterministički režim: SEED=39, legacy Adam za M1, TF deterministic,
    single-thread, shuffle=False, seedovani inicijalizatori i dropout.
  • Snima rezultate u TXT i ispisuje ukupno vreme.

Pokretanje:
    cd 
    source 
    python loto_keras3D_LSTM_v2.py
"""





import os

SEED = 39
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import random
import time
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytz
import tensorflow as tf
from sklearn.metrics import label_ranking_average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import Callback, ReduceLROnPlateau
from tensorflow.keras.layers import (
    BatchNormalization,
    Bidirectional,
    Dense,
    Dropout,
    GRU,
    Input,
    LSTM,
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2

# Na M1/M2 Macu novi Adam zna da bude spor.
try:
    from tensorflow.keras.optimizers.legacy import Adam  # type: ignore
except Exception:
    from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
try:
    tf.keras.utils.set_random_seed(SEED)
except Exception:
    pass

try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except Exception:
    pass


# ============================================================
# Konfiguracija
# ============================================================
CSV_PATH = "/Users/4c/Desktop/GHQ/data/loto7_4620_k41.csv"
OUT_TXT = "/Users/4c/Desktop/GHQ/KvantniRegresor/loto_keras3D_LSTM_v2_predikcija.txt"

N_MIN, N_MAX = 1, 39
K = 7
LOOK_BACK = 10
BACKTEST_N = 100
VAL_N = 200
EPOCHS = 4620
BATCH = 64
LR = 1e-3


def stamp() -> str:
    return datetime.now(pytz.timezone("Europe/Belgrade")).strftime("%d.%m.%Y_%H.%M.%S")


T0 = time.time()
print()
print("🔁 loto_keras3D_LSTM_v2 — start ", stamp())
print()


# ============================================================
# 1) Učitavanje i validacija CSV-a
# ============================================================
df = pd.read_csv(CSV_PATH, header=None).iloc[:, :K].astype(int)
draws = np.sort(df.values, axis=1)
N = draws.shape[0]

if not ((draws >= N_MIN) & (draws <= N_MAX)).all():
    raise ValueError("CSV ima brojeve van opsega 1..39.")
for i, row in enumerate(draws):
    if len(set(row.tolist())) != K:
        raise ValueError(f"Red {i} nema 7 jedinstvenih brojeva: {row.tolist()}")

print(f"✅ CSV učitan: {CSV_PATH}")
print(f"   broj izvlačenja: {N}, brojeva po kolu: {K}")
print()


# ============================================================
# 2) Multi-hot i pomoćne statistike
# ============================================================
def draws_to_multihot(rows: np.ndarray) -> np.ndarray:
    out = np.zeros((rows.shape[0], N_MAX), dtype=np.float32)
    for i, row in enumerate(rows):
        out[i, row - 1] = 1.0
    return out


Y_full = draws_to_multihot(draws)


def gap_features(rows: np.ndarray) -> np.ndarray:
    """Prosečan gap brojeva u kolu, računat iz prethodne istorije."""
    n = rows.shape[0]
    last_seen = np.full(N_MAX, -1, dtype=int)
    avg_gap = np.zeros((n, 1), dtype=np.float32)

    for i, row in enumerate(rows):
        gaps = []
        for v in row:
            idx = v - 1
            gaps.append(i - last_seen[idx] if last_seen[idx] >= 0 else i + 1)
        avg_gap[i, 0] = float(np.mean(gaps))
        for v in row:
            last_seen[v - 1] = i
    return avg_gap


sum_col = draws.sum(axis=1, keepdims=True).astype(np.float32)
odd_col = (draws % 2 == 1).sum(axis=1, keepdims=True).astype(np.float32)
low_col = (draws <= 19).sum(axis=1, keepdims=True).astype(np.float32)
range_col = (draws.max(axis=1, keepdims=True) - draws.min(axis=1, keepdims=True)).astype(np.float32)
avg_gap_col = gap_features(draws)

stats_raw = np.concatenate([sum_col, odd_col, low_col, range_col, avg_gap_col], axis=1)
stats_scaler = StandardScaler()
stats_scaled = stats_scaler.fit_transform(stats_raw).astype(np.float32)

# 44 kanala po vremenskom koraku: 39 multi-hot + 5 skaliranih statistika.
step_features = np.concatenate([Y_full, stats_scaled], axis=1).astype(np.float32)


# ============================================================
# 3) Sekvence: X[i] = prethodnih LOOK_BACK kola, y[i] = kolo i
# ============================================================
def make_sequences(features: np.ndarray, targets: np.ndarray, look_back: int):
    X, Y = [], []
    for i in range(look_back, len(features)):
        X.append(features[i - look_back:i])
        Y.append(targets[i])
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)


X_all, Y_all = make_sequences(step_features, Y_full, LOOK_BACK)
n_total = X_all.shape[0]
n_train = n_total - BACKTEST_N
assert n_train > VAL_N + 200, "Premalo podataka za train/val/back-test."

X_train_full, Y_train_full = X_all[:n_train], Y_all[:n_train]
X_tr, Y_tr = X_train_full[:-VAL_N], Y_train_full[:-VAL_N]
X_val, Y_val = X_train_full[-VAL_N:], Y_train_full[-VAL_N:]
X_back, Y_back = X_all[n_train:], Y_all[n_train:]
X_next = step_features[-LOOK_BACK:].reshape(1, LOOK_BACK, step_features.shape[1]).astype(np.float32)

print(f"✅ Sekvence: X_all.shape = {X_all.shape}, Y_all.shape = {Y_all.shape}")
print(f"   train={X_tr.shape[0]}  val={X_val.shape[0]}  back={X_back.shape[0]}")
print()


# ============================================================
# 4) Weighted BCE za 7/39 neravnotežu
# ============================================================
def make_loss():
    pos = float(Y_tr.sum() / Y_tr.size)
    w_pos = (1.0 - pos) / pos

    def weighted_bce(y_true, y_pred):
        weights = y_true * w_pos + (1.0 - y_true)
        eps = 1e-7
        y_pred_c = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        loss = -(y_true * tf.math.log(y_pred_c) + (1.0 - y_true) * tf.math.log(1.0 - y_pred_c))
        return tf.reduce_mean(loss * weights)

    return weighted_bce


# ============================================================
# 5) Modeli
# ============================================================
def build_bilstm(input_shape, seed=SEED):
    init = tf.keras.initializers.GlorotUniform(seed=seed)
    inp = Input(shape=input_shape)
    x = Bidirectional(
        LSTM(64, return_sequences=False, kernel_initializer=init, recurrent_initializer=init),
        merge_mode="concat",
    )(inp)
    x = BatchNormalization()(x)
    x = Dropout(0.30, seed=seed)(x)
    x = Dense(96, activation="relu", kernel_initializer=init, kernel_regularizer=l2(1e-5))(x)
    x = Dropout(0.25, seed=seed + 1)(x)
    out = Dense(N_MAX, activation="sigmoid", kernel_initializer=init)(x)
    return Model(inp, out, name="BiLSTM")


def build_gru(input_shape, seed=SEED + 11):
    init = tf.keras.initializers.GlorotUniform(seed=seed)
    inp = Input(shape=input_shape)
    x = GRU(96, return_sequences=True, kernel_initializer=init, recurrent_initializer=init)(inp)
    x = Dropout(0.25, seed=seed)(x)
    x = GRU(48, return_sequences=False, kernel_initializer=init, recurrent_initializer=init)(x)
    x = BatchNormalization()(x)
    x = Dense(96, activation="relu", kernel_initializer=init, kernel_regularizer=l2(1e-5))(x)
    x = Dropout(0.25, seed=seed + 1)(x)
    out = Dense(N_MAX, activation="sigmoid", kernel_initializer=init)(x)
    return Model(inp, out, name="GRU")


class KeepBestWeights(Callback):
    """Pamti težine epohe sa najvećim val_auc bez prekidanja treninga."""

    def __init__(self):
        super().__init__()
        self.best_auc = -np.inf
        self.best_epoch = 0
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val_auc = logs.get("val_auc")
        if val_auc is not None and float(val_auc) > self.best_auc:
            self.best_auc = float(val_auc)
            self.best_epoch = int(epoch) + 1
            self.best_weights = [w.copy() for w in self.model.get_weights()]


def train_one(builder, name):
    model = builder((LOOK_BACK, step_features.shape[1]))
    model.compile(
        optimizer=Adam(LR),
        loss=make_loss(),
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )

    keeper = KeepBestWeights()
    callbacks = [
        ReduceLROnPlateau(monitor="val_loss", patience=8, factor=0.5, min_lr=1e-5, verbose=0),
        keeper,
    ]

    print(f"⚛️ Treniram {name} ({EPOCHS} epoha) ...")
    hist = model.fit(
        X_tr,
        Y_tr,
        validation_data=(X_val, Y_val),
        epochs=EPOCHS,
        batch_size=BATCH,
        verbose=0,
        shuffle=False,
        callbacks=callbacks,
    )

    final_auc = float(hist.history["val_auc"][-1])
    final_weights = [w.copy() for w in model.get_weights()]
    best_weights = keeper.best_weights if keeper.best_weights is not None else final_weights
    print(
        f"   ✅ {name}: epohe={EPOCHS}, best_epoch={keeper.best_epoch}, "
        f"best_val_auc={keeper.best_auc:.4f}, final_val_auc={final_auc:.4f}"
    )
    return model, best_weights, final_weights


# ============================================================
# 6) Trening
# ============================================================
m_bilstm, w_bilstm_best, w_bilstm_final = train_one(build_bilstm, "BiLSTM")
m_gru, w_gru_best, w_gru_final = train_one(build_gru, "GRU")
print()


def predict_with(model, weights, X):
    model.set_weights(weights)
    return model.predict(X, verbose=0)


# ============================================================
# 7) Top-K, metrike, back-test
# ============================================================
def topk_from_scores(scores_1d: np.ndarray, k: int = K) -> np.ndarray:
    scores = np.asarray(scores_1d, dtype=float)
    order = np.lexsort((np.arange(N_MAX), -scores))
    return np.sort(order[:k] + 1)


def avg_hits(scores_2d, Y):
    hits = 0
    for i in range(scores_2d.shape[0]):
        true_set = set(np.where(Y[i] == 1)[0] + 1)
        pred_set = set(topk_from_scores(scores_2d[i]).tolist())
        hits += len(true_set & pred_set)
    return hits / scores_2d.shape[0]


def safe_auc(Y, scores):
    try:
        return roc_auc_score(Y, scores, average="macro")
    except Exception:
        return float("nan")


def safe_lrap(Y, scores):
    try:
        return label_ranking_average_precision_score(Y.astype(int), scores)
    except Exception:
        return float("nan")


print(f"🧪 Back-test (poslednjih {BACKTEST_N} izvlačenja):")
scores_back = {
    "BiLSTM_best": predict_with(m_bilstm, w_bilstm_best, X_back),
    "BiLSTM_final": predict_with(m_bilstm, w_bilstm_final, X_back),
    "GRU_best": predict_with(m_gru, w_gru_best, X_back),
    "GRU_final": predict_with(m_gru, w_gru_final, X_back),
}
scores_back["ENSEMBLE_best"] = (scores_back["BiLSTM_best"] + scores_back["GRU_best"]) / 2.0
scores_back["ENSEMBLE_final"] = (scores_back["BiLSTM_final"] + scores_back["GRU_final"]) / 2.0

ORDER = [
    "BiLSTM_best",
    "BiLSTM_final",
    "GRU_best",
    "GRU_final",
    "ENSEMBLE_best",
    "ENSEMBLE_final",
]

print(f"   {'model':<16} {'hits/7':>8} {'hit%':>7} {'AUC':>7} {'LRAP':>7}")
for name in ORDER:
    s = scores_back[name]
    h = avg_hits(s, Y_back)
    a = safe_auc(Y_back, s)
    l = safe_lrap(Y_back, s)
    print(f"   {name:<16} {h:>8.3f} {100*h/K:>6.1f}% {a:>7.3f} {l:>7.3f}")
print(f"   (slučajan baseline ≈ {7*7/39:.3f} hits/7)")
print()


# ============================================================
# 8) Predikcija sledećeg kola
# ============================================================
scores_next = {
    "BiLSTM_best": predict_with(m_bilstm, w_bilstm_best, X_next)[0],
    "BiLSTM_final": predict_with(m_bilstm, w_bilstm_final, X_next)[0],
    "GRU_best": predict_with(m_gru, w_gru_best, X_next)[0],
    "GRU_final": predict_with(m_gru, w_gru_final, X_next)[0],
}
scores_next["ENSEMBLE_best"] = (scores_next["BiLSTM_best"] + scores_next["GRU_best"]) / 2.0
scores_next["ENSEMBLE_final"] = (scores_next["BiLSTM_final"] + scores_next["GRU_final"]) / 2.0

preds = {name: topk_from_scores(scores_next[name]) for name in ORDER}

print("🎯 Predikcija SLEDEĆEG kola:")
for name in ORDER:
    tag = "🏁" if name.startswith("ENSEMBLE") else "  "
    print(f"   {tag} {name:<16} -> {preds[name].tolist()}")
print()


# ============================================================
# 9) Validacija, opis, snimanje, vreme
# ============================================================
def describe(pick: np.ndarray) -> str:
    return (
        f"suma={int(pick.sum())}, "
        f"neparnih={int((pick % 2 == 1).sum())}/{K}, "
        f"niskih(≤19)={int((pick <= 19).sum())}/{K}, "
        f"raspon={int(pick.max() - pick.min())}"
    )


for name in ORDER:
    p = preds[name]
    assert len(set(p.tolist())) == K
    assert p.min() >= N_MIN and p.max() <= N_MAX
    assert list(p) == sorted(p.tolist())
    print(f"✅ {name:<16} validan ({describe(p)}).")

with open(OUT_TXT, "a", encoding="utf-8") as f:
    f.write(f"\n--- {stamp()} (seed={SEED}, N={N}, epochs={EPOCHS}) ---\n")
    for name in ORDER:
        p = preds[name]
        f.write(f"{name:<16} -> {p.tolist()}  ({describe(p)})\n")

print(f"📝 Snimljeno u: {OUT_TXT}")
print()
print("🔁 loto_keras3D_LSTM_v2 — stop ", stamp())
elapsed = time.time() - T0
print(f"⏱  Ukupno vreme: {str(timedelta(seconds=int(elapsed)))}  ({elapsed:.1f} s)")
print()



"""

🔁 loto_keras3D_LSTM_v2 — start  24.05.2026_14.05.01

✅ CSV učitan: /data/loto7_4620_k41.csv
   broj izvlačenja: 4620, brojeva po kolu: 7

✅ Sekvence: X_all.shape = (4610, 10, 44), Y_all.shape = (4610, 39)
   train=4310  val=200  back=100

⚛️ Treniram BiLSTM (4620 epoha) ...
   ✅ BiLSTM: epohe=4620, best_epoch=1, best_val_auc=0.5205, final_val_auc=0.5019
⚛️ Treniram GRU (4620 epoha) ...
   ✅ GRU: epohe=4620, best_epoch=1, best_val_auc=0.5159, final_val_auc=0.5027

🧪 Back-test (poslednjih 100 izvlačenja):
   model              hits/7    hit%     AUC    LRAP
   BiLSTM_best         1.310   18.7%   0.503   0.250
   BiLSTM_final        1.340   19.1%   0.515   0.255
   GRU_best            1.340   19.1%   0.525   0.247
   GRU_final           1.250   17.9%   0.512   0.254
   ENSEMBLE_best       1.400   20.0%   0.515   0.255
   ENSEMBLE_final      1.270   18.1%   0.512   0.250
   (slučajan baseline ≈ 1.256 hits/7)

🎯 Predikcija SLEDEĆEG kola:
      BiLSTM_best      -> [8, 15, 23, 25, 31, 34, 37]
      BiLSTM_final     -> [5, 8, 10, 15, 26, 31, 34]
      GRU_best         -> [7, 15, 23, 25, 31, 33, 34]
      GRU_final        -> [1, 10, 13, 23, 26, 30, 36]
   🏁 ENSEMBLE_best    -> [8, 15, 23, 25, 31, 34, 37]
   🏁 ENSEMBLE_final   -> [1, 2, 10, 25, 26, 30, 36]

✅ BiLSTM_best      validan (suma=173, neparnih=5/7, niskih(≤19)=2/7, raspon=29).
✅ BiLSTM_final     validan (suma=129, neparnih=3/7, niskih(≤19)=4/7, raspon=29).
✅ GRU_best         validan (suma=168, neparnih=6/7, niskih(≤19)=2/7, raspon=27).
✅ GRU_final        validan (suma=139, neparnih=3/7, niskih(≤19)=3/7, raspon=35).
✅ ENSEMBLE_best    validan (suma=173, neparnih=5/7, niskih(≤19)=2/7, raspon=29).
✅ ENSEMBLE_final   validan (suma=130, neparnih=2/7, niskih(≤19)=3/7, raspon=35).
📝 Snimljeno u: /Users/4c/Desktop/GHQ/KvantniRegresor/loto_keras3D_LSTM_v2_predikcija.txt

🔁 loto_keras3D_LSTM_v2 — stop  24.05.2026_15.09.49
⏱  Ukupno vreme: 1:04:47  (3887.9 s)
"""
