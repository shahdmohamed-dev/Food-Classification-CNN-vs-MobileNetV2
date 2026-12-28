import json
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("STARTED")

train_dir = "food11/train"

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# Save class indices so GUI loads them reliably
with open("class_indices.json", "w") as f:
    json.dump(train_data.class_indices, f)
print("Class indices saved →", train_data.class_indices)

print("DATA LOADED")

# =========================
# PRETRAINED MODEL (MobileNetV2)
# =========================
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)
base_model.trainable = False  # Phase 1: freeze all base layers

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(11, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("PHASE 1 — TRAINING CLASSIFIER HEAD...")

early_stop1 = EarlyStopping(
    monitor='val_accuracy',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

history1 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    callbacks=[early_stop1]
)

print(f"\nPhase 1 done — best val_accuracy: {max(history1.history['val_accuracy']):.4f}")

# =========================
# PHASE 2 — FINE-TUNING
# Unfreeze last 30 layers of MobileNetV2.
# CRITICAL: use a very small LR (1e-5) — 100x smaller than Phase 1.
# A high LR here destroys the pretrained ImageNet weights.
# =========================
print("\nPHASE 2 — FINE-TUNING TOP LAYERS...")

base_model.trainable = True

# Freeze everything except the last 30 layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Recompile with low LR — this is the critical fix
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-7,
    verbose=1
)

early_stop2 = EarlyStopping(
    monitor='val_accuracy',
    patience=7,
    restore_best_weights=True,
    verbose=1
)

history2 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    callbacks=[early_stop2, reduce_lr]
)

print(f"\nPhase 2 done — best val_accuracy: {max(history2.history['val_accuracy']):.4f}")

model.save("food_model.h5")
print("MODEL SAVED → food_model.h5")

# =========================
# PLOTS (both phases combined)
# =========================
acc   = history1.history['accuracy']     + history2.history['accuracy']
vacc  = history1.history['val_accuracy'] + history2.history['val_accuracy']
loss  = history1.history['loss']         + history2.history['loss']
vloss = history1.history['val_loss']     + history2.history['val_loss']

split = len(history1.history['accuracy'])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(acc,  label='train')
ax1.plot(vacc, label='validation')
ax1.axvline(split, color='gray', linestyle='--', label='fine-tune start')
ax1.set_title('MobileNetV2 — Accuracy')
ax1.set_xlabel('Epoch')
ax1.legend()

ax2.plot(loss,  label='train')
ax2.plot(vloss, label='validation')
ax2.axvline(split, color='gray', linestyle='--', label='fine-tune start')
ax2.set_title('MobileNetV2 — Loss')
ax2.set_xlabel('Epoch')
ax2.legend()

plt.tight_layout()
plt.savefig("pretrained_training_curves.png", dpi=150)
plt.show()
print("Plot saved → pretrained_training_curves.png")