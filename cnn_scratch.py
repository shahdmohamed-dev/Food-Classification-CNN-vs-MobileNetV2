import json
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("STARTED SCRATCH CNN")

train_dir = "food11/train"

# =========================
# DATA — smaller image size works much better for a scratch CNN
# 224x224 is overkill without pretrained weights; 96x96 gives the
# model a manageable spatial footprint and trains ~6× faster.
# =========================
IMG_SIZE = (96, 96)
BATCH   = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    shear_range=0.2,
    fill_mode='nearest',
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# Save class indices so the GUI loads them reliably (not fragile sorted() guess)
with open("class_indices.json", "w") as f:
    json.dump(train_data.class_indices, f)
print("Class indices saved →", train_data.class_indices)

print("DATA LOADED")

# =========================
# SCRATCH CNN
#
# Key fixes vs original:
#  • Smaller input (96×96) → network doesn't drown in spatial noise
#  • L2 regularization on Conv + Dense → prevents overfitting
#  • Extra conv block (5 total) with gradual filter growth
#  • GlobalAveragePooling instead of raw Flatten → far fewer params,
#    better generalization, same trick that makes MobileNet work well
#  • Two Dense layers before softmax → more capacity at the top
#  • Dropout 0.4 (was 0.5) — less aggressive, pairs better with L2
# =========================
reg = regularizers.l2(1e-4)

model = models.Sequential([

    # Block 1
    layers.Conv2D(32, (3,3), padding='same', activation='relu',
                  kernel_regularizer=reg, input_shape=(*IMG_SIZE, 3)),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3,3), padding='same', activation='relu',
                  kernel_regularizer=reg),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),
    layers.Dropout(0.1),

    # Block 2
    layers.Conv2D(64, (3,3), padding='same', activation='relu',
                  kernel_regularizer=reg),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3,3), padding='same', activation='relu',
                  kernel_regularizer=reg),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),
    layers.Dropout(0.15),

    # Block 3
    layers.Conv2D(128, (3,3), padding='same', activation='relu',
                  kernel_regularizer=reg),
    layers.BatchNormalization(),
    layers.Conv2D(128, (3,3), padding='same', activation='relu',
                  kernel_regularizer=reg),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),
    layers.Dropout(0.2),

    # Block 4
    layers.Conv2D(256, (3,3), padding='same', activation='relu',
                  kernel_regularizer=reg),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2, 2),
    layers.Dropout(0.25),

    # Block 5  (added)
    layers.Conv2D(512, (3,3), padding='same', activation='relu',
                  kernel_regularizer=reg),
    layers.BatchNormalization(),

    # GlobalAveragePooling instead of raw Flatten
    layers.GlobalAveragePooling2D(),

    # Classifier head
    layers.Dense(256, activation='relu', kernel_regularizer=reg),
    layers.BatchNormalization(),
    layers.Dropout(0.4),

    layers.Dense(128, activation='relu', kernel_regularizer=reg),
    layers.Dropout(0.3),

    layers.Dense(11, activation='softmax')
])

model.summary()
print("MODEL BUILT")

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =========================
# CALLBACKS
#  • EarlyStopping with patience=10 (was 6) — gives the model more time
#  • ReduceLROnPlateau — halves LR when val_loss stalls, huge for scratch CNNs
# =========================
early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=4,
    min_lr=1e-6,
    verbose=1
)

print("TRAINING...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=60,          # more ceiling; early stopping will cut this short
    callbacks=[early_stop, reduce_lr]
)

print("TRAINING DONE")

model.save("scratch_food_model.h5")
print("MODEL SAVED → scratch_food_model.h5")

# =========================
# PLOTS
# =========================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history['accuracy'],    label='train')
ax1.plot(history.history['val_accuracy'], label='validation')
ax1.set_title('Scratch CNN — Accuracy')
ax1.set_xlabel('Epoch')
ax1.legend()

ax2.plot(history.history['loss'],    label='train')
ax2.plot(history.history['val_loss'], label='validation')
ax2.set_title('Scratch CNN — Loss')
ax2.set_xlabel('Epoch')
ax2.legend()

plt.tight_layout()
plt.savefig("scratch_training_curves.png", dpi=150)
plt.show()
print("Plot saved → scratch_training_curves.png")