import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import cv2
import os
import json

try:
    import tensorflowjs as tfjs
    TFJS_AVAILABLE = True
except ImportError:
    TFJS_AVAILABLE = False
    print("tensorflowjs not found. Will save .h5 model only.")

DATASET_PATH = '../dataset/signLanguage-Dataset-15-WithStillImages.npy'
MODEL_DIR = '../public/model'
IMG_SIZE = 64
EPOCHS = 20 # Increased slightly as CNN converges fast on small images
BATCH_SIZE = 32

def load_data():
    if not os.path.exists(DATASET_PATH):
        print(f"Dataset not found at {DATASET_PATH}")
        return None, None

    print("Loading .npy file...")
    try:
        data = np.load(DATASET_PATH, allow_pickle=True)
    except Exception as e:
        print(f"Error loading .npy file: {e}")
        return None, None

    X = []
    y = []

    print(f"Processing {len(data)} samples...")
    for i, sample in enumerate(data):
        label = int(sample[-1])
        pixels = sample[:-1]
        
        if len(pixels) != 90000:
            continue
            
        # Reshape to 300x300
        image = pixels.reshape((300, 300)).astype(np.uint8)
        
        # Resize to 64x64
        image_resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
        
        # Expand dims for channel (64, 64, 1)
        image_final = np.expand_dims(image_resized, axis=-1)
        
        # Normalize 0-1
        image_final = image_final.astype('float32') / 255.0
        
        X.append(image_final)
        y.append(label)

    X = np.array(X)
    y = np.array(y)
    
    return X, y

def train_cnn():
    X, y = load_data()
    if X is None:
        return

    print(f"Data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

    # Encode labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    num_classes = len(np.unique(y_encoded))
    print(f"Classes: {encoder.classes_}")
    
    # Save class mapping
    class_mapping = {int(i): int(label) for i, label in enumerate(encoder.classes_)}
    with open('class_mapping.json', 'w') as f:
        json.dump(class_mapping, f)

    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    # CNN Model
    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(X_test, y_test))

    # Save as .keras
    model.save('sign_lang_cnn.keras')
    print("Saved sign_lang_cnn.keras")

    # Save as SavedModel (for TFJS conversion robustness)
    model.export('sign_lang_cnn_saved_model')
    print("Saved sign_lang_cnn_saved_model")

    if TFJS_AVAILABLE:
        if not os.path.exists(MODEL_DIR):
            os.makedirs(MODEL_DIR)
        # tfjs.converters.save_keras_model(model, MODEL_DIR) # This might still fail if tfjs not importable
        print("Skipping direct TFJS conversion, use external converter.")
    else:
        print("Skipping TFJS conversion (tensorflowjs not installed).")

if __name__ == '__main__':
    train_cnn()
