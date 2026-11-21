import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44, 45, 46)
TRAIN_SEED, TEST_SEED = 2026, 2027
CARDINALITIES = np.tile([4, 13], 5)
CLASSES = (
    "High card", "One pair", "Two pairs", "Three of a kind", "Straight",
    "Flush", "Full house", "Four of a kind", "Straight flush", "Royal flush",
)


def load_data():
    folder = ROOT / "Dataset"
    train = np.loadtxt(folder / "poker-hand-training-true.data", delimiter=",", dtype=np.uint8)
    test = np.loadtxt(folder / "poker-hand-testing.data", delimiter=",", dtype=np.uint8)
    return train, test


def hand_ids(cards):
    """Use the same integer ID for every ordering of the same five cards."""
    card = 13 * (cards[:, ::2].astype(np.int32) - 1) + cards[:, 1::2] - 1
    return np.sort(card, axis=1) @ (52 ** np.arange(5, dtype=np.int64))


def sample_indices(labels, size, seed):
    """Allocate up to five hands per class first, then sample proportionally."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(labels, minlength=len(CLASSES))
    quota = np.minimum(counts, 5)
    if not quota.sum() <= size <= len(labels):
        raise ValueError(f"Sample size must be between {quota.sum()} and {len(labels)}.")
    remaining = counts - quota
    if remaining.sum():
        exact = remaining * ((size - quota.sum()) / remaining.sum())
        extra = np.floor(exact).astype(int)
        order = np.argsort(-(exact - extra), kind="stable")
        extra[order[:size - quota.sum() - extra.sum()]] += 1
        quota += extra
    indices = [rng.choice(np.flatnonzero(labels == c), n, replace=False)
               for c, n in enumerate(quota)]
    return rng.permutation(np.concatenate(indices))


def select_split(logs, train_size, test_size):
    train, test = load_data()

    def indices(rows, size, seed):
        if size == len(rows):
            return np.arange(size, dtype=np.int32)
        return np.sort(sample_indices(rows[:, -1], size, seed)).astype(np.int32)

    test_ids = indices(test, test_size, TEST_SEED)
    truth = test[test_ids, -1]
    test_hands = hand_ids(test[test_ids, :10])
    shared = np.isin(hand_ids(train[:, :10]), test_hands)
    pool = np.arange(len(train), dtype=np.int32)
    policy = "official training file"
    if train_size < len(train) and test_size < len(test):
        disjoint = pool[~shared]
        if len(disjoint) >= train_size and len(np.unique(train[disjoint, -1])) == len(CLASSES):
            pool, policy = disjoint, "exclude test hands in every card order"
    train_ids = pool[indices(train[pool], train_size, TRAIN_SEED)]
    np.savez_compressed(logs / "splits.npz", train=train_ids, test=test_ids, truth=truth)
    return dict(train_counts=np.bincount(train[train_ids, -1], minlength=10).tolist(),
                test_counts=np.bincount(truth, minlength=10).tolist(),
                population_test_counts=np.bincount(test[:, -1], minlength=10).tolist(),
                train_pool_policy=policy, train_rows_also_in_test_any_card_order=int(shared[train_ids].sum()))


def read_inputs(logs):
    cfg = json.loads((logs / "settings.json").read_text())
    train, test = load_data()
    with np.load(logs / "splits.npz") as split:
        training, testing = train[split["train"]], test[split["test"]]
    return cfg, training[:, :10], training[:, -1], testing[:, :10]


def configure_device(tf, cfg):
    devices = tf.config.list_physical_devices("GPU")
    if cfg["device"] == "cpu":
        tf.config.set_visible_devices([], "GPU")
        print("TensorFlow device: CPU")
        return "/CPU:0"
    if not devices:
        raise RuntimeError("TensorFlow cannot see an NVIDIA GPU. Check nvidia-smi and the README GPU check.")
    tf.config.set_visible_devices(devices[0], "GPU")
    tf.config.experimental.set_memory_growth(devices[0], True)
    print("TensorFlow device:", tf.config.experimental.get_device_details(devices[0]))
    return "/GPU:0"


def save_predictions(logs, model, seed, predictions, info):
    path = logs / f"{model}_{seed}.npz"
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as out:
        np.savez_compressed(out, prediction=np.asarray(predictions, dtype=np.uint8),
                            info=json.dumps(info))
    temp.replace(path)
