import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)

# ==========================
# LOAD DATA
# ==========================
DATA_DIR = "sequence"

actions = [
    "menyetir",
    "memancing",
    "dingin",
    "foto",
    "gerah",
    "jam"
]

X = []
y = []

for action in actions:

    folder = os.path.join(DATA_DIR, action)

    for file in os.listdir(folder):

        if file.endswith(".npy"):

            path = os.path.join(folder, file)

            sequence = np.load(path)

            X.append(sequence)
            y.append(action)

X = np.array(X)

# ==========================
# LABEL ENCODER
# ==========================
encoder = LabelEncoder()

y = encoder.fit_transform(y)

y = to_categorical(y)

# ==========================
# SPLIT DATA
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train :", X_train.shape)
print("Test  :", X_test.shape)

# ==========================
# MODEL LSTM
# ==========================
model = Sequential()

model.add(
    LSTM(
        64,
        return_sequences=True,
        activation="tanh",
        input_shape=(30,126)
    )
)

model.add(Dropout(0.3))

model.add(
    LSTM(
        128,
        return_sequences=False,
        activation="tanh"
    )
)

model.add(Dropout(0.3))

model.add(Dense(64, activation="relu"))

model.add(Dense(
    len(actions),
    activation="softmax"
))

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ==========================
# CALLBACK
# ==========================
os.makedirs("models", exist_ok=True)

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        "models/model_gesture.h5",
        save_best_only=True,
        monitor="val_accuracy"
    )
]

# ==========================
# TRAINING
# ==========================
history = model.fit(
    X_train,
    y_train,
    validation_data=(
        X_test,
        y_test
    ),
    epochs=100,
    batch_size=16,
    callbacks=callbacks
)

# ==========================
# EVALUASI
# ==========================
loss, acc = model.evaluate(
    X_test,
    y_test
)
from sklearn.metrics import confusion_matrix

pred = model.predict(X_test)

y_pred = np.argmax(pred, axis=1)
y_true = np.argmax(y_test, axis=1)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_true,
        y_pred
    )
)

print(f"\nAccuracy : {acc:.4f}")

# ==========================
# SAVE LABEL
# ==========================
np.save(
    "models/gesture_labels.npy",
    encoder.classes_
)