import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import os

# ---------------- PATHS ----------------
test_dir = "data/test"
os.makedirs("results", exist_ok=True)

# ---------------- LOAD MODEL ----------------
# Always load the best saved model (.keras format)
model = tf.keras.models.load_model("models/crop_model.keras")

# ---------------- DATA GENERATOR ----------------
test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

# ---------------- EVALUATION ----------------
loss, acc = model.evaluate(test_gen, verbose=0)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {acc:.4f}")

# ---------------- PREDICTIONS ----------------
preds = model.predict(test_gen)
y_pred = np.argmax(preds, axis=1)
y_true = test_gen.classes
class_labels = list(test_gen.class_indices.keys())

# ---------------- CONFUSION MATRIX ----------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.savefig("results/confusion_matrix.png")
plt.close()

# Normalized Confusion Matrix
cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
plt.figure(figsize=(8, 6))
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Normalized Confusion Matrix")
plt.savefig("results/confusion_matrix_normalized.png")
plt.close()

# ---------------- CLASSIFICATION REPORT ----------------
report = classification_report(y_true, y_pred, target_names=class_labels)
print(report)

with open("results/classification_report.txt", "w") as f:
    f.write(report)

# ---------------- SAVE PREDICTIONS ----------------
results_df = pd.DataFrame({
    "Filename": test_gen.filenames,
    "TrueLabel": [class_labels[i] for i in y_true],
    "PredLabel": [class_labels[i] for i in y_pred]
})
results_df.to_csv("results/test_predictions.csv", index=False)

print("✅ Evaluation complete. Results saved in 'results/' folder.")