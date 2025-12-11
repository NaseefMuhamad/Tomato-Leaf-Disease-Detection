import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import os

# ---------------- PATHS ----------------
train_dir = "data/train"
val_dir   = "data/val"
test_dir  = "data/test"

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ---------------- IMAGE GENERATORS ----------------
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)
val_datagen   = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
test_datagen  = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir, target_size=(224,224), batch_size=32, class_mode="categorical"
)
val_gen   = val_datagen.flow_from_directory(
    val_dir, target_size=(224,224), batch_size=32, class_mode="categorical"
)
test_gen  = test_datagen.flow_from_directory(
    test_dir, target_size=(224,224), batch_size=32, class_mode="categorical", shuffle=False
)

# ---------------- DATASET INFO ----------------
print("Train samples:", train_gen.samples)
print("Val samples:", val_gen.samples)
print("Test samples:", test_gen.samples)
print("Classes:", train_gen.class_indices)

# ---------------- BUILD MODEL ----------------
base_model = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224,224,3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)
preds = Dense(train_gen.num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=preds)

# Fine-tune last 20 layers
for layer in base_model.layers[-20:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ---------------- CALLBACKS ----------------
early_stop = EarlyStopping(
    monitor="val_accuracy",   # better to monitor accuracy than loss for classification
    patience=3,               # stop if no improvement for 3 epochs
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    filepath="models/crop_model.keras",  # overwrite with best model
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)

callbacks = [early_stop, checkpoint]

# ---------------- TRAIN ----------------
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=30,
    callbacks=callbacks
)

# ---------------- EVALUATE ----------------
loss, acc = model.evaluate(test_gen, verbose=0)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {acc:.4f}")

# ---------------- PLOT CURVES ----------------
plt.figure(figsize=(10,4))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.xlabel("Epochs"); plt.ylabel("Accuracy")
plt.legend(); plt.title("Accuracy"); plt.grid(True)

# Loss
plt.subplot(1,2,2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epochs"); plt.ylabel("Loss")
plt.legend(); plt.title("Loss"); plt.grid(True)

plt.tight_layout()
plt.savefig("results/training_curves.png")
plt.close()

print("✅ Training complete. Best model saved to 'models/crop_model.keras'. Curves saved to 'results/training_curves.png'.")