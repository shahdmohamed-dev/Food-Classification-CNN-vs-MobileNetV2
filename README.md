# Food Image Classification — MobileNetV2 vs. CNN from Scratch

A deep learning computer vision project that classifies food images into 11 categories and compares the performance of two Convolutional Neural Network (CNN) approaches:

- Pre-trained MobileNetV2 using Transfer Learning and Fine-tuning.
- Custom CNN trained from scratch.

The project includes a desktop GUI that allows users to select an image and compare predictions from both trained models.

## Features

- Food image classification into 11 categories
- Custom CNN architecture
- Transfer Learning using MobileNetV2
- Fine-tuning of pre-trained layers
- Image preprocessing and data augmentation
- Training and validation performance visualization
- Prediction confidence scores
- Top-3 predictions from both models
- Confusion Matrix and Classification Report
- Interactive desktop GUI using Tkinter

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11.9 |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | CNN, MobileNetV2 |
| Data Processing | NumPy, SciPy |
| Visualization | Matplotlib |
| Model Evaluation | Scikit-learn |
| Desktop GUI | Tkinter, Pillow |
| Model Storage | HDF5 |

## Food Categories

The system supports 11 food classes:

- Apple Pie
- Cheesecake
- Chicken Curry
- French Fries
- Fried Rice
- Hamburger
- Hot Dog
- Ice Cream
- Omelette
- Pizza
- Sushi

## Model Architectures

### 1. MobileNetV2 — Transfer Learning

- Pre-trained ImageNet weights
- Input image size: 224 x 224
- Global Average Pooling
- Dense classification layers
- Dropout regularization
- Softmax output for 11 classes
- Two-phase training strategy
- Fine-tuning of the last 30 MobileNetV2 layers

### 2. CNN from Scratch

- Input image size: 96 x 96
- Five convolutional blocks
- Batch Normalization
- Max Pooling
- Global Average Pooling
- L2 regularization
- Dropout
- Dense classification layers
- Softmax output for 11 classes
- Early Stopping and ReduceLROnPlateau

## Model Performance

Approximate final-epoch results based on the recorded training curves:

| Model | Training Accuracy | Validation Accuracy |
|---|---:|---:|
| MobileNetV2 | 89% | 80.4% |
| CNN from Scratch | 79.5% | 72.3% |

MobileNetV2 achieved higher validation accuracy in the recorded training runs.

These results represent validation performance, not independently measured test accuracy.

### MobileNetV2 Training Curves

![MobileNetV2 Training Curves](pretrained_training_curves.png)

### Scratch CNN Training Curves

![Scratch CNN Training Curves](scratch_training_curves.png)

## Dataset

The project uses a food image dataset organized into 11 categories.

The original dataset is not included in this repository due to its large size.

To train the models, provide the dataset locally using the following directory structure:

```text
food11/
├── train/
├── test/
└── validate/
```

Each directory contains subfolders corresponding to the food classes.

The current training scripts use an 80/20 training-validation split from the train directory.

The saved models can classify new images without downloading the full dataset.

## Installation

Tested using Python 3.11.9.

Create a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run the Application

Launch the desktop GUI:

```powershell
python gui.py
```

Select a food image to view predictions and confidence scores from both models.

## Test a Single Image

```powershell
python test.py "path/to/image.jpg"
```

The script returns the predicted food category and confidence score.

## Train the Models

Train MobileNetV2:

```powershell
python main.py
```

Train the custom CNN:

```powershell
python cnn_scratch.py
```

Training will generate the saved H5 models, class mapping, and training curves.

## Model Evaluation

Generate the MobileNetV2 Confusion Matrix and Classification Report using the validation split:

```powershell
python evaluate.py
```

Check the number of files in each training class:

```powershell
python check_balance.py
```

## Project Structure

```text
Food-Classification/
├── main.py
├── cnn_scratch.py
├── gui.py
├── test.py
├── evaluate.py
├── check_balance.py
├── class_indices.json
├── food_model.h5
├── scratch_food_model.h5
├── pretrained_training_curves.png
├── scratch_training_curves.png
├── requirements.txt
├── .gitignore
└── README.md
```

## Future Improvements

- Expand the number of food categories
- Improve model generalization
- Evaluate both models on an independent test set
- Deploy the classification system as a web application
- Optimize models for mobile and real-time inference
