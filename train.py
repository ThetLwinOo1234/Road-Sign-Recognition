import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

AUTOTUNE = tf.data.AUTOTUNE
SEED = 42
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_ALIASES = {}


def parse_args():
    parser = argparse.ArgumentParser(description="Train a road sign classifier.")
    parser.add_argument("--train-dir", default="dataset/train", help="Training dataset directory.")
    parser.add_argument("--extra-train-dir", action="append", default=[],
                        help="Optional extra training dataset directory.")
    parser.add_argument("--test-dir", default="dataset/test", help="Test dataset directory.")
    parser.add_argument("--img-size", type=int, default=96, help="Image size for training.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=20, help="Base training epochs.")
    parser.add_argument("--fine-tune-epochs", type=int, default=10, help="Fine-tuning epochs.")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--fine-tune-lr", type=float, default=1e-5, help="Fine-tuning learning rate.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout before final layer.")
    parser.add_argument("--unfreeze-layers", type=int, default=20, help="Layers to unfreeze for fine-tuning.")
    parser.add_argument("--model-path", default="roadsign_model.keras", help="Best model output path.")
    parser.add_argument("--export-h5", default="roadsign_model.h5", help="Optional H5 export path.")
    parser.add_argument("--labels-path", default="class_names.json", help="Path to save class names JSON.")
    return parser.parse_args()


def canonical_label(name):
    return LABEL_ALIASES.get(name, name)


def collect_samples(root_dir):
    root_path = Path(root_dir)
    if not root_path.exists(): raise FileNotFoundError(f"Path not found: {root_dir}")
    samples = []
    class_dirs = sorted([p for p in root_path.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    for class_dir in class_dirs:
        label = canonical_label(class_dir.name)
        for file_path in class_dir.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in VALID_EXTENSIONS:
                samples.append((str(file_path), label))
    return samples


def encode_samples(samples, class_to_index):
    paths, labels = [], []
    skipped = 0
    for image_path, label_name in samples:
        if label_name not in class_to_index:
            skipped += 1;
            continue
        paths.append(image_path);
        labels.append(class_to_index[label_name])
    return np.asarray(paths), np.asarray(labels, dtype=np.int32), skipped


def stratified_split(paths, labels, val_ratio, seed):
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for class_id in np.unique(labels):
        class_indices = np.where(labels == class_id)[0]
        rng.shuffle(class_indices)
        n_val = max(1, int(round(len(class_indices) * val_ratio)))
        val_idx.extend(class_indices[:n_val]);
        train_idx.extend(class_indices[n_val:])
    return paths[train_idx], labels[train_idx], paths[val_idx], labels[val_idx]


def decode_and_resize(path, label, image_size):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, [image_size, image_size], antialias=True)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def build_dataset(paths, labels, image_size, batch_size, training):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training: dataset = dataset.shuffle(len(paths), seed=SEED)
    dataset = dataset.map(lambda p, y: decode_and_resize(p, y, image_size), num_parallel_calls=AUTOTUNE)
    return dataset.batch(batch_size).prefetch(AUTOTUNE)


def compute_class_weights(labels, num_classes):
    counts = np.bincount(labels, minlength=num_classes)
    total = counts.sum()
    return {i: float(total / (num_classes * count)) if count > 0 else 1.0 for i, count in enumerate(counts)}, counts


def build_model(image_size, num_classes, dropout):
    augmentation = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ], name="augmentation")

    # ✅ ပြင်ဆင်လိုက်သည့်နေရာ: weights="imagenet" (Transfer Learning)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False  # အရင်ဆုံး အပေါ်ထပ်ကိုပဲ train မယ်

    inputs = layers.Input(shape=(image_size, image_size, 3))
    x = augmentation(inputs)
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="preprocess")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs, outputs), base_model


def compile_model(model, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )


def main():
    args = parse_args()
    train_samples = collect_samples(args.train_dir)
    for extra_dir in args.extra_train_dir: train_samples.extend(collect_samples(extra_dir))

    class_names = sorted({label for _, label in train_samples})
    class_to_index = {name: i for i, name in enumerate(class_names)}

    train_paths, train_labels, _ = encode_samples(train_samples, class_to_index)
    tp, tl, vp, vl = stratified_split(train_paths, train_labels, args.val_split, SEED)

    train_ds = build_dataset(tp, tl, args.img_size, args.batch_size, training=True)
    val_ds = build_dataset(vp, vl, args.img_size, args.batch_size, training=False)

    model, base_model = build_model(args.img_size, len(class_names), args.dropout)
    compile_model(model, args.learning_rate)

    weights, _ = compute_class_weights(tl, len(class_names))

    # Phase 1: Train Head
    print("\nPhase 1: Training classification head...")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=weights)

    # Phase 2: Fine-tuning
    if args.fine_tune_epochs > 0:
        print("\nPhase 2: Fine-tuning backbone...")
        base_model.trainable = True
        compile_model( model, args.fine_tune_lr)
        model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs, class_weight=weights)

        # -------- Test Dataset --------
        print("\nEvaluating test dataset accuracy...")
        test_samples = collect_samples(args.test_dir)
        test_paths, test_labels, skipped = encode_samples(test_samples, class_to_index)
        test_ds = build_dataset(test_paths, test_labels, args.img_size, args.batch_size, training=False)

        loss, accuracy = model.evaluate(test_ds)
        print(f"Test Accuracy: {accuracy * 100:.2f}%")  # ✅ Accuracy displayed in %

    # Save
    model.save(args.export_h5)
    Path(args.labels_path).write_text(json.dumps(class_names, indent=2))
    print(f"\nTraining complete. Model saved as {args.export_h5}")


if __name__ == "__main__":
    main()