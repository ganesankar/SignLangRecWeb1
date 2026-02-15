import json
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflowjs as tfjs
import os

DATASET_FILE = 'dataset.json'
MODEL_DIR = '../public/model'
EPOCHS = 50
BATCH_SIZE = 32

def load_data():
    if not os.path.exists(DATASET_FILE):
        print(f"Dataset file {DATASET_FILE} not found. Run extract_landmarks.py first.")
        return None, None

    with open(DATASET_FILE, 'r') as f:
        data = json.load(f)

    X = []
    y = []

    for sample in data:
        landmarks = sample['landmarks']
        # Flatten landmarks: [x1, y1, z1, x2, y2, z2, ...]
        features = []
        for lm in landmarks:
            features.extend([lm['x'], lm['y'], lm['z']])
        
        X.append(features)
        y.append(sample['label'])

    X = np.array(X)
    y = np.array(y)

    return X, y

def train_model():
    print("Loading data...")
    X, y = load_data()
    if X is None:
        return

    print(f"Data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

    # Encode labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    num_classes = len(np.unique(y_encoded))
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {encoder.classes_}")

    # Save class mapping
    class_mapping = {int(i): int(label) for i, label in enumerate(encoder.classes_)}
    with open('class_mapping.json', 'w') as f:
        json.dump(class_mapping, f)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    # Build Model
    # Input shape: 63 (21 landmarks * 3 coords)
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_shape=(63,)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    # Train
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test)
    )

    # Save Model
    print("Saving model...")
    # Save as Keras format first
    model.save('sign_lang_model.h5')
    
    # Convert to TFJS
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        
    tfjs.converters.save_keras_model(model, MODEL_DIR)
    print(f"Model saved to {MODEL_DIR}")

if __name__ == '__main__':
    train_model()
