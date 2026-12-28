import os

train_path = "food11/train"

for folder in os.listdir(train_path):
    folder_path = os.path.join(train_path, folder)

    if os.path.isdir(folder_path):
        count = len(os.listdir(folder_path))
        print(folder, ":", count)