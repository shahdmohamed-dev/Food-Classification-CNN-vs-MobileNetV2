import json
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

print("LOADING MODELS...")

pretrained_model = load_model("food_model.h5")
scratch_model    = load_model("scratch_food_model.h5")

print("MODELS LOADED")

# =========================
# LOAD CLASS NAMES FROM SAVED INDEX FILE
# Using sorted() was fragile — if the folder order on disk differed
# between the two training runs you'd get silent mis-labeling.
# Both training scripts now write class_indices.json, so we load that.
# =========================
with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

# Invert: {class_name: index} → {index: class_name}
classes = {v: k for k, v in class_indices.items()}
print("Classes loaded:", classes)

# ──────────────────────────────────────────────
# IMPORTANT: the scratch model was trained on 96×96 images.
# The pretrained model was trained on 224×224 images.
# We must resize to the correct size for each model.
# ──────────────────────────────────────────────
PRETRAINED_SIZE = (224, 224)
SCRATCH_SIZE    = (96,  96)


def preprocess(file_path, target_size):
    img = image.load_img(file_path, target_size=target_size)
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr /= 255.0
    return arr


def predict_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
    )
    if not file_path:
        return

    # Pretrained model — 224×224
    arr1  = preprocess(file_path, PRETRAINED_SIZE)
    pred1 = pretrained_model.predict(arr1, verbose=0)

    # Scratch model — 96×96
    arr2  = preprocess(file_path, SCRATCH_SIZE)
    pred2 = scratch_model.predict(arr2, verbose=0)

    class1 = classes[np.argmax(pred1)]
    class2 = classes[np.argmax(pred2)]
    conf1  = np.max(pred1) * 100
    conf2  = np.max(pred2) * 100

    # Top-3 for each model
    top3_idx1  = np.argsort(pred1[0])[::-1][:3]
    top3_idx2  = np.argsort(pred2[0])[::-1][:3]
    top3_str1  = "\n".join(f"  {classes[i]}: {pred1[0][i]*100:.1f}%" for i in top3_idx1)
    top3_str2  = "\n".join(f"  {classes[i]}: {pred2[0][i]*100:.1f}%" for i in top3_idx2)

    # Display image
    img_show = Image.open(file_path).resize((280, 280))
    photo    = ImageTk.PhotoImage(img_show)
    image_label.config(image=photo)
    image_label.image = photo  # keep reference

    result_label.config(
        text=(
            f"━━ Pretrained (MobileNetV2) ━━\n"
            f"✅ {class1}  ({conf1:.1f}%)\n"
            f"Top 3:\n{top3_str1}\n\n"
            f"━━ Scratch CNN ━━\n"
            f"✅ {class2}  ({conf2:.1f}%)\n"
            f"Top 3:\n{top3_str2}"
        )
    )


# =========================
# GUI LAYOUT
# =========================
root = tk.Tk()
root.title("Food Classifier — MobileNetV2 vs Scratch CNN")
root.resizable(False, False)

header = tk.Label(
    root,
    text="🍕 Food Image Classifier",
    font=("Helvetica", 16, "bold"),
    pady=10
)
header.pack()

tk.Button(
    root,
    text="Choose Image",
    command=predict_image,
    font=("Helvetica", 12),
    bg="#4CAF50",
    fg="white",
    padx=12,
    pady=6
).pack(pady=10)

image_label = tk.Label(root)
image_label.pack()

result_label = tk.Label(
    root,
    text="Upload an image to see predictions",
    justify="left",
    font=("Courier", 11),
    padx=20,
    pady=10
)
result_label.pack(pady=10)

root.mainloop()