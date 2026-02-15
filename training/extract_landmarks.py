import numpy as np
import cv2
import mediapipe as mp
import json
import os

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Initialize MediaPipe Tasks Hand Landmarker
base_options = python.BaseOptions(model_asset_path='../public/models/hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options,
                                       num_hands=1,
                                       min_hand_detection_confidence=0.5)
detector = vision.HandLandmarker.create_from_options(options)

DATASET_PATH = '../dataset/signLanguage-Dataset-15-WithStillImages.npy'
OUTPUT_FILE = 'dataset.json'

def process_dataset():
    if not os.path.exists(DATASET_PATH):
        print(f"Dataset not found at {DATASET_PATH}")
        return

    print("Loading .npy file...")
    try:
        data = np.load(DATASET_PATH, allow_pickle=True)
    except Exception as e:
        print(f"Error loading .npy file: {e}")
        return
    
    print(f"Data shape: {data.shape}")
    
    processed_data = []
    
    # Iterate through samples
    for i, sample in enumerate(data):
        # Extract label (last element)
        label = int(sample[-1])
        
        # Extract image pixels (all but last)
        pixels = sample[:-1]
        
        # Check if length matches 300x300
        if len(pixels) != 90000:
            print(f"Skipping sample {i}: expected 90000 pixels, got {len(pixels)}")
            continue
            
        if i == 0:
            print(f"Sample 0 raw min: {pixels.min()}, max: {pixels.max()}")

        # Reshape to 300x300 (Grayscale)
        image = pixels.reshape((300, 300)).astype(np.uint8)
        
        # Convert to RGB (MediaPipe requires RGB)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Save first image to debug
        if i == 0:
            cv2.imwrite('debug_image.png', image)
            print("Saved debug_image.png")
            # Print center patch
            center_patch = image[145:155, 145:155]
            print("Center 10x10 patch:")
            print(center_patch)
            
        # Create MediaPipe Image
        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            results = detector.detect(mp_image)
            
            if results.hand_landmarks:
                landmarks = results.hand_landmarks[0]
                # Convert landmarks to list of dictionaries
                landmark_list = []
                for lm in landmarks:
                    landmark_list.append({
                        'x': lm.x,
                        'y': lm.y,
                        'z': lm.z
                    })
                
                processed_data.append({
                    'label': label,
                    'landmarks': landmark_list
                })
        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            continue
            
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(data)} samples...")

    print(f"Finished processing. Extracted {len(processed_data)} usable samples.")
    
    # Save to JSON
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(processed_data, f)
    
    print(f"Saved dataset to {OUTPUT_FILE}")

if __name__ == '__main__':
    process_dataset()
