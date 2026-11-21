import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from qiskit.circuit.library import zz_feature_map
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.algorithms import QSVC
from qiskit_machine_learning.kernels import FidelityQuantumKernel, FidelityStatevectorKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute

from data import CARDINALITIES, SEEDS, configure_device, read_inputs, save_predictions

QUBITS = 10
DIM = 2 ** QUBITS


def angles(cards):
    return np.pi * (cards.astype(float) - 1) / CARDINALITIES


def kernel_functions(tf):
    bits = (np.arange(DIM)[:, None] >> np.arange(QUBITS)) & 1
    parity = bits[:, :-1] ^ bits[:, 1:]
    basis = tf.constant(np.concatenate((bits, parity), axis=1).T, dtype=tf.float64)

    @tf.function(input_signature=[tf.TensorSpec([None, QUBITS], tf.float64)])
    def encode(x):
        pairs = (np.pi - x[:, :-1]) * (np.pi - x[:, 1:])
        phase = 2.0 * tf.matmul(tf.concat((x, pairs), axis=1), basis)
        diagonal = tf.cast(tf.complex(tf.cos(phase), tf.sin(phase)), tf.complex64)
        state = diagonal
        # Two Qiskit ZZ repetitions give D H D H |0>. Apply the middle H by butterflies.
        for qubit in range(QUBITS):
            width = 2 ** qubit
            blocks = tf.reshape(state, [-1, DIM // (2 * width), 2, width])
            a, b = tf.unstack(blocks, num=2, axis=2)
            state = tf.reshape(tf.stack([a + b, a - b], axis=2), [-1, DIM])
        return (diagonal * state) / DIM

    spec = tf.TensorSpec([None, DIM], tf.complex64)

    @tf.function(input_signature=[spec, spec])
    def fidelity(a, b):
        overlap = tf.matmul(a, b, adjoint_b=True)
        return tf.clip_by_value(tf.square(tf.abs(overlap)), 0., 1.)

    return encode, fidelity


def training_kernel(states, fidelity, n, block):
    gram = np.empty((n, n), dtype=np.float64)
    for i in range(0, n, block):
        j = min(i + block, n)
        tile = fidelity(states[i:j], states[:j]).numpy()
        gram[i:j, :i] = tile[:, :i]
        gram[:i, i:j] = tile[:, :i].T
        diagonal = tile[:, i:j]
        gram[i:j, i:j] = 0.5 * (diagonal + diagonal.T)
    np.fill_diagonal(gram, 1.0)
    return gram


def record(logs, seed, pred, info, circuit, n, m):
    info.update(qubits=circuit.num_qubits, depth=circuit.depth(), repetitions=2,
                entanglement="linear", C=1.0, unique_train_pairs_off_diagonal=n * (n - 1) // 2,
                test_train_pairs=m * n)
    with (logs / f"QSVC_{seed}.log").open("a") as out:
        print(json.dumps(dict(seed=seed, train=n, test=m, **info)), file=out)
    save_predictions(logs, "QSVC", seed, pred, info)


def exact_runs(logs, cfg, circuit, x_train, y_train, x_test, tf):
    n, m, block = len(y_train), len(x_test), cfg["kernel_block"]
    encode, fidelity = kernel_functions(tf)
    sample = angles(x_train[np.linspace(0, n - 1, min(8, n), dtype=int)])
    reference = FidelityStatevectorKernel(feature_map=circuit, shots=None).evaluate(sample)
    sample_states = encode(sample)
    check = fidelity(sample_states, sample_states).numpy()
    np.testing.assert_allclose(check, reference, rtol=2e-5, atol=2e-6)
    max_error = float(np.abs(check - reference).max())
    print(f"Qiskit fidelity check: max absolute error {max_error:.3g}")

    start = perf_counter()
    states = tf.concat([encode(angles(x_train[i:i + block])) for i in range(0, n, block)], axis=0)
    gram = training_kernel(states, fidelity, n, block)
    train_kernel_s = perf_counter() - start
    print(f"Training kernel: {n:,} x {n:,}, {gram.nbytes / 2**30:.2f} GiB in host RAM")

    def fit(seed):
        start = perf_counter()
        order = np.random.default_rng(seed).permutation(n)
        model = QSVC(quantum_kernel="precomputed", C=1.0, cache_size=1024, random_state=seed)
        model.fit(gram[np.ix_(order, order)], y_train[order])
        return order, model, perf_counter() - start

    def predict(fitted, tile):
        order, model, _ = fitted
        start = perf_counter()
        pred = model.predict(np.take(tile, order, axis=1))
        return pred, perf_counter() - start

    predictions = np.empty((len(SEEDS), m), dtype=np.uint8)
    predict_s = np.zeros(len(SEEDS))
    with ThreadPoolExecutor(max_workers=cfg["q_jobs"]) as pool:
        fits = list(pool.map(fit, SEEDS))
        del gram
        print(f"Fitted {len(fits)} QSVCs. Predicting {m:,} shared test hands.")

        def test_tile(i):
            start = perf_counter()
            tile = fidelity(encode(angles(x_test[i:i + block])), states).numpy().astype(np.float64)
            return tile, perf_counter() - start

        tile, test_kernel_s = test_tile(0)
        for i in range(0, m, block):
            j = min(i + block, m)
            futures = [pool.submit(predict, fitted, tile) for fitted in fits]
            if j < m:
                tile, seconds = test_tile(j)
                test_kernel_s += seconds
            for k, future in enumerate(futures):
                pred, elapsed = future.result()
                predictions[k, i:j] = pred
                predict_s[k] += elapsed
            if i == 0 or (i // block + 1) % 50 == 0 or j == m:
                print(f"Predicted {j:,}/{m:,}")

    for k, seed in enumerate(SEEDS):
        _, model, solver_fit_s = fits[k]
        info = dict(fit_s=solver_fit_s + train_kernel_s / len(SEEDS),
                    predict_s=float(predict_s[k]) + test_kernel_s / len(SEEDS),
                    solver_fit_s=solver_fit_s, solver_predict_s=float(predict_s[k]),
                    shared_train_kernel_s=train_kernel_s, shared_test_kernel_s=test_kernel_s,
                    shared_seed_count=len(SEEDS), qiskit_check_max_abs_error=max_error,
                    kernel="statevector_fidelity", state_dtype="complex64", shots=0,
                    support_vectors=int(model.n_support_.sum()))
        record(logs, seed, predictions[k], info, circuit, n, m)


def sampled_runs(logs, cfg, circuit, x_train, y_train, x_test):
    block = min(64, cfg["kernel_block"])
    for seed in SEEDS:
        start = perf_counter()
        order = np.random.default_rng(seed).permutation(len(y_train))
        sampler = StatevectorSampler(default_shots=cfg["shots"], seed=seed)
        kernel = FidelityQuantumKernel(feature_map=circuit, fidelity=ComputeUncompute(sampler),
                                       max_circuits_per_job=128)
        model = QSVC(quantum_kernel=kernel, C=1.0, random_state=seed)
        model.fit(angles(x_train[order]), y_train[order])
        fitted = perf_counter()
        pred = np.concatenate([model.predict(angles(x_test[i:i + block]))
                               for i in range(0, len(x_test), block)])
        info = dict(fit_s=fitted - start, predict_s=perf_counter() - fitted,
                    kernel=type(kernel).__name__, shots=cfg["shots"], shared_seed_count=1,
                    support_vectors=int(model.n_support_.sum()))
        record(logs, seed, pred, info, circuit, len(y_train), len(x_test))


if __name__ == "__main__":
    logs = Path(sys.argv[1])
    cfg, x_train, y_train, x_test = read_inputs(logs)
    started = perf_counter()
    circuit = zz_feature_map(QUBITS, reps=2, entanglement="linear")
    print(f"Qiskit ZZ feature map: {QUBITS} qubits, depth={circuit.depth()}, shots={cfg['shots']}")
    if cfg["shots"]:
        sampled_runs(logs, cfg, circuit, x_train, y_train, x_test)
    else:
        import tensorflow as tf

        device = configure_device(tf, cfg)
        tf.config.experimental.enable_tensor_float_32_execution(False)
        with tf.device(device):
            exact_runs(logs, cfg, circuit, x_train, y_train, x_test, tf)
    print(f"Five QSVC fits and their predictions took {perf_counter() - started:.2f} wall-clock seconds.")
