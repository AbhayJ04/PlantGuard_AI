"""Train a MobileNetV2 transfer-learning classifier."""
from pathlib import Path
import json
import argparse
import tensorflow as tf
from tensorflow.keras import layers

def load_split(path, image_size, batch_size, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        path,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
        shuffle=shuffle,
        seed=42 if shuffle else None
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/split")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-epochs", type=int, default=12)
    parser.add_argument("--fine-tune-epochs", type=int, default=8)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    data_dir, out_dir = Path(args.data), Path(args.artifacts)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = load_split(data_dir / "train", args.image_size, args.batch_size, True)
    val_ds = load_split(data_dir / "val", args.image_size, args.batch_size, False)
    class_names = train_ds.class_names
    if class_names != val_ds.class_names:
        raise ValueError("Train and validation class folders do not match.")

    with open(out_dir / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.12),
        layers.RandomZoom(0.12),
        layers.RandomContrast(0.10),
    ], name="augmentation")

    base = tf.keras.applications.MobileNetV2(
        input_shape=(args.image_size, args.image_size, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False

    inputs = layers.Input(shape=(args.image_size, args.image_size, 3))
    x = augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(len(class_names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            out_dir / "best_model.keras",
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2, min_lr=1e-6
        ),
    ]

    print("\nStage 1: train classification head")
    model.fit(
        train_ds, validation_data=val_ds,
        epochs=args.head_epochs, callbacks=callbacks
    )

    print("\nStage 2: fine-tune final MobileNetV2 layers")
    base.trainable = True
    # Freeze most of the backbone; fine-tune only the last 30 layers.
    for layer in base.layers[:-30]:
        layer.trainable = False
    # Keep BatchNorm layers frozen for more stable small-dataset fine-tuning.
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.fit(
        train_ds, validation_data=val_ds,
        epochs=args.fine_tune_epochs, callbacks=callbacks
    )

    best = tf.keras.models.load_model(out_dir / "best_model.keras")
    best.save(out_dir / "plantguard_model.keras")
    print(f"\nSaved model to {out_dir / 'plantguard_model.keras'}")
    print(f"Classes ({len(class_names)}): {class_names}")

if __name__ == "__main__":
    main()
