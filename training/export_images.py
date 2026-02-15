import numpy as np
import cv2
import os
import shutil

DATASET_PATH = '../dataset/signLanguage-Dataset-15-WithStillImages.npy'
OUTPUT_DIR = 'images'

def export_images():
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
    
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)
    
    # Iterate through samples
    for i, sample in enumerate(data):
        try:
            # Extract label (last element)
            label = int(sample[-1])
            
            # Extract image pixels (all but last)
            pixels = sample[:-1]
            if len(pixels) != 90000:
                continue

            # Reshape to 300x300
            image = pixels.reshape((300, 300)).astype(np.uint8)
            
            # Create label directory if needed
            label_dir = os.path.join(OUTPUT_DIR, str(label))
            if not os.path.exists(label_dir):
                os.makedirs(label_dir)
                
            # Save image
            filename = os.path.join(label_dir, f"{i}.png")
            cv2.imwrite(filename, image)
            
            if (i + 1) % 100 == 0:
                print(f"Exported {i + 1}/{len(data)} images...")
                
        except Exception as e:
            print(f"Error processing sample {i}: {e}")

    print(f"Finished exporting images to {OUTPUT_DIR}")

if __name__ == '__main__':
    export_images()
