import numpy as np

try:
    data = np.load('dataset/signLanguage-Dataset-15-WithStillImages.npy', allow_pickle=True)
    print(f"Data type: {type(data)}")
    if isinstance(data, np.ndarray):
        print(f"Shape: {data.shape}")
        if data.size > 0:
             print(f"First element sample: {data[0]}")
             # Check if it has labels and landmarks
             if isinstance(data[0], dict) or (hasattr(data[0], 'keys')):
                 print(f"Keys: {data[0].keys()}")
             elif isinstance(data[0], list) or isinstance(data[0], np.ndarray):
                 print(f"First item content: {data[0]}")
    else:
        print("Not an ndarray")
except Exception as e:
    print(f"Error: {e}")
