import os
import sys
from pathlib import Path
from time import perf_counter

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow.compat.v1 as tf

from data import configure_device, read_inputs, save_predictions
from tabnet_model import TabNet

tf.disable_eager_execution()
tf.logging.set_verbosity(tf.logging.ERROR)


def batches(count, batch, seed, start, steps):
    epoch, offset = divmod(start * batch, count)
    order = np.random.default_rng([seed, epoch]).permutation(count)[offset:]
    for step in range(start + 1, steps + 1):
        if len(order) < batch:
            epoch += 1
            order = np.concatenate((order, np.random.default_rng([seed, epoch]).permutation(count)))
        yield step, order[:batch].astype(np.int32)
        order = order[batch:]


def train_and_predict(x_train, y_train, x_test, seed, cfg, checkpoint, log):
    start = perf_counter()
    steps, batch, ghost = cfg["steps"], cfg["batch"], cfg["ghost"]
    with tf.Graph().as_default():
        tf.keras.utils.set_random_seed(seed)
        tf.set_random_seed(seed)
        rows = tf.placeholder(tf.int32, [batch])
        train_cards = tf.gather(tf.constant(x_train.astype(np.int32)), rows)
        cards = tf.placeholder_with_default(train_cards, [None, 10])
        target = tf.gather(tf.constant(y_train.astype(np.int32)), rows)
        fields, columns = {}, []
        for i in range(10):
            name = f"field_{i}"
            if i % 2 == 0:
                fields[name] = cards[:, i] - 1
                suits = tf.feature_column.categorical_column_with_identity(name, 4)
                columns.append(tf.feature_column.embedding_column(suits, dimension=1))
            else:
                fields[name] = cards[:, i]
                columns.append(tf.feature_column.numeric_column(name, dtype=tf.int32))

        # The first pass builds the mask for the four decision outputs.
        model = TabNet(columns=columns, num_features=10, feature_dim=32, output_dim=16,
                       num_decision_steps=5, relaxation_factor=1.5, batch_momentum=0.95,
                       virtual_batch_size=ghost, num_classes=10)
        encoded, entropy = model.encoder(fields, reuse=False, is_training=True)
        logits, _ = model.classify(encoded, reuse=False)
        loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=target, logits=logits)) + 1e-6 * entropy
        global_step = tf.train.get_or_create_global_step()
        rate = tf.train.exponential_decay(0.01, global_step, 500, 0.95)
        optimizer = tf.train.AdamOptimizer(rate)
        with tf.control_dependencies(tf.get_collection(tf.GraphKeys.UPDATE_OPS)):
            grads = optimizer.compute_gradients(loss)
            train_op = optimizer.apply_gradients(
                [(tf.clip_by_value(g, -2000.0, 2000.0), v) for g, v in grads], global_step=global_step)

        encoded_test, _ = model.encoder(fields, reuse=True, is_training=False)
        test_logits, _ = model.classify(encoded_test, reuse=True)
        predict = tf.argmax(test_logits, axis=1, output_type=tf.int32)
        trainable_parameters = sum(v.shape.num_elements() for v in tf.trainable_variables())
        elapsed = tf.Variable(0., dtype=tf.float64, trainable=False, name="fit_seconds")
        seconds = tf.placeholder(tf.float64, [])
        save_seconds = elapsed.assign(seconds)
        saver = tf.train.Saver(max_to_keep=2, save_relative_paths=True)
        config = tf.ConfigProto(allow_soft_placement=True, intra_op_parallelism_threads=cfg["cpu_threads"],
                                inter_op_parallelism_threads=2)
        config.gpu_options.allow_growth = True
        checkpoint.mkdir(parents=True, exist_ok=True)
        with tf.Session(config=config) as session:
            latest = tf.train.latest_checkpoint(str(checkpoint))
            if latest:
                saver.restore(session, latest)
            else:
                session.run(tf.global_variables_initializer())
            first, previous = session.run([global_step, elapsed])
            log(f"seed={seed} train={len(y_train)} test={len(x_test)} start_step={first} target_steps={steps}")
            for step, indices in batches(len(y_train), batch, seed, int(first), steps):
                if step == 1 or step % 500 == 0 or step == steps:
                    _, value = session.run([train_op, loss], {rows: indices})
                    log(f"step={step} train_loss={value:.6f}")
                else:
                    session.run(train_op, {rows: indices})
                if step % 5000 == 0 or step == steps:
                    session.run(save_seconds, {seconds: previous + perf_counter() - start})
                    saver.save(session, str(checkpoint / "model"), global_step=step, write_meta_graph=False)
            fitted = perf_counter()
            predicted = np.concatenate([
                session.run(predict, {cards: x_test[i:i + 8192].astype(np.int32)})
                for i in range(0, len(x_test), 8192)
            ])
            finished = perf_counter()
    return predicted, dict(fit_s=float(previous + fitted - start), predict_s=finished - fitted,
                           steps=steps, decision_steps=4, batch_size=batch, virtual_batch_size=ghost,
                           trainable_parameters=trainable_parameters)


if __name__ == "__main__":
    logs, seed = Path(sys.argv[1]), int(sys.argv[2])
    cfg, x_train, y_train, x_test = read_inputs(logs)
    configure_device(tf, cfg)
    pred, info = train_and_predict(x_train, y_train, x_test, seed, cfg,
                                   logs / "checkpoints" / f"TabNet_{seed}", print)
    save_predictions(logs, "TabNet", seed, pred, info)
    print(info)
