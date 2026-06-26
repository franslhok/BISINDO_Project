import os
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

DATA_DIR = "dataset/huruf"

X = []
y = []

for label in os.listdir(DATA_DIR):

    label_path = os.path.join(DATA_DIR, label)

    if not os.path.isdir(label_path):
        continue

    for file in os.listdir(label_path):

        if not file.endswith(".npy"):
            continue

        path = os.path.join(
            label_path,
            file
        )

        data = np.load(path)

        # skip kosong
        if data.shape == (0,):
            continue

        # 1 tangan -> jadikan 126
        if data.shape == (63,):

            padding = np.zeros(63)

            data = np.concatenate(
                [data, padding]
            )

        # hanya ambil yang valid
        if data.shape != (126,):
            continue

        X.append(data)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Total Data :", len(X))
print("Shape      :", X.shape)

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = MLPClassifier(
    hidden_layer_sizes=(256,128),
    max_iter=500,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

acc = accuracy_score(
    y_test,
    pred
)

print(f"Accuracy : {acc:.4f}")

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/model_huruf.pkl"
)

joblib.dump(
    scaler,
    "models/scaler_huruf.pkl"
)

np.save(
    "models/label_huruf.npy",
    encoder.classes_
)

print("Jumlah Data :", len(X))
print("Shape Data  :", X.shape)
print("Model Huruf Tersimpan")