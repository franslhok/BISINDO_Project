import os
import numpy as np

DATA_DIR = "dataset/huruf"

shapes = {}

for label in os.listdir(DATA_DIR):

    label_path = os.path.join(DATA_DIR, label)

    if not os.path.isdir(label_path):
        continue

    for file in os.listdir(label_path):

        if file.endswith(".npy"):

            path = os.path.join(
                label_path,
                file
            )

            data = np.load(path)

            shape = data.shape

            shapes[shape] = shapes.get(shape, 0) + 1

print("\nSEMUA SHAPE:")
print("="*30)

for shape, jumlah in shapes.items():
    print(shape, ":", jumlah)