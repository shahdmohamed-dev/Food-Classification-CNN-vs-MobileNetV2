import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

model = tf.keras.models.load_model("food_model.h5")

with open("class_indices.json") as f:
    class_indices = json.load(f)
label_map = {v: k for k, v in class_indices.items()}
labels = [label_map[i] for i in range(len(label_map))]

val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
val_data = val_datagen.flow_from_directory(
    "food11/train", target_size=(224,224), batch_size=32,
    class_mode='categorical', subset='validation', shuffle=False
)

y_true = val_data.classes
y_pred = np.argmax(model.predict(val_data), axis=1)

from sklearn.metrics import confusion_matrix, classification_report
cm = confusion_matrix(y_true, y_pred)
print("LABELS:", labels)
print("CM:", cm.tolist())
print(classification_report(y_true, y_pred, target_names=labels))