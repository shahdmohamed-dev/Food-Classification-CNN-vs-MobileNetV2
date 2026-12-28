import json
import argparse
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

parser = argparse.ArgumentParser(
    description="Food Image Classification"
)

parser.add_argument("image_path")

args = parser.parse_args()

with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

classes = {v: k for k, v in class_indices.items()}

model = load_model("food_model.h5", compile=False)

img = image.load_img(
    args.image_path,
    target_size=(224, 224)
)

img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array /= 255.0

prediction = model.predict(img_array, verbose=0)

class_index = int(np.argmax(prediction))
class_name = classes[class_index]
confidence = float(np.max(prediction)) * 100

print("Predicted class:", class_name)
print(f"Confidence: {confidence:.2f}%")