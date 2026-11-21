# Poker hand classification with TabNet and a quantum kernel

TabNet and a Qiskit quantum support vector classifier (QSVC) predict ten poker-hand classes from the same five cards. Both reference papers and the full UCI dataset are included.

| Profile | Training hands per model | Shared test hands | TabNet updates per seed | Batch / ghost batch | Fits per model |
|---|---:|---:|---:|---:|---:|
| `full` (default) | 25,010 | 1,000,000 | 50,000 | 4,096 / 1,024 | 5 |
| `quick` | 1,024 | 2,048 | 300 | 128 / 32 | 5 |

## Run on Ubuntu

Use Python 3.12 on Ubuntu x86-64 with an NVIDIA driver supporting CUDA 12.5. Extract the ZIP, open a terminal in `Poker_QAP`, and run the commands below. The requirements install the CUDA libraries. [TensorFlow installation](https://www.tensorflow.org/install/pip)

```bash
nvidia-smi
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python Experiments/run.py --name full_gpu
```

For a short local test, run `python Experiments/run.py --profile quick --train-size 128 --test-size 256 --steps 5 --name smoke`. Resume an interrupted full run with `python Experiments/run.py --resume full_gpu`. TabNet checkpoints every 5,000 updates and at the final step. An interrupted exact quantum stage restarts its five fits together.

## Models

```mermaid
flowchart TD
    A["Same five-card hands"] --> B["TabNet suit embeddings and numeric ranks"]
    A --> C["10-qubit ZZ feature map"]
    B --> D["Four TabNet decision outputs"]
    C --> E["Fidelity kernel and multiclass QSVC"]
    D --> F["Compare ten-class predictions across five seeds"]
    E --> F
```

**TabNet** retains the Google Research encoder and the published decision and attention widths of 16 each. Adam starts at 0.01 and decays by a factor of 0.95 every 500 updates. The authors tuned on 6,000 validation hands before their final full-data fit. This runner uses their published settings directly. Their 99.2% test accuracy is a reference value. [Paper, Table 3 and appendix](https://arxiv.org/abs/1908.07442) · [Original code](https://github.com/google-research/google-research/blob/5b09c22d73a9d35eb6c5d2a99b95677a45053466/tabnet/tabnet_model.py)

**QSVC** uses one qubit per field, the angle `π × (code − 1) / cardinality`, two nearest-neighbor ZZ layers and a one-versus-one SVM with `C=1`. The GPU batches the exact squared statevector overlaps using complex64 amplitudes. The quantum worker first checks eight hands against Qiskit’s reference kernel. For small finite-shot experiments, `--shots` selects Qiskit’s local circuit sampler. [Quantum kernel paper](https://doi.org/10.1038/s41586-019-0980-2) · [Qiskit circuit](https://quantum.cloud.ibm.com/docs/en/api/qiskit/2.1/qiskit.circuit.library.zz_feature_map)

**Workstation settings.** The RTX 4500 Ada handles one model stage at a time. The 4.66 GiB training kernel stays in host RAM alongside up to five concurrent SVM working copies. The GPU streams 1,024 test hands per block while the Threadripper scores the previous block. TensorFlow uses up to 24 intra-op threads by default. Tune these settings with `--kernel-block`, `--q-jobs` and `--cpu-threads`.

## Outputs and interpretation

| Folder | Files generated automatically |
|---|---|
| `Logs/<name>/` | Settings, split indices and labels, per-seed logs and predictions, checkpoints, caches and `runs.json` |
| `Results/<name>/` | `scores.png`, `class_recall.png`, `confusion.png`, `runtime.png` and three CSV tables |

Seeds 42–46 vary TabNet initialization and minibatch order, and the training row order of five separate QSVC fits. Exact QSVC scores can coincide. The full profile keeps every official row and logs cross-split matches of the same five cards. Smaller stratified splits are fixed across seeds and exclude matches when size and class coverage permit.

Graphs show five-run means, with sample standard deviations on the score, recall and timing plots. QSVC timings allocate one fifth of shared kernel work to each fit. The logs include raw timings, TabNet’s trainable parameter count and each QSVC’s support-vector count.

### Result graphs

<!-- Add the generated figure here after a run, e.g. ![Five-run comparison](Results/full_gpu/scores.png) -->
