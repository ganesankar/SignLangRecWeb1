import numpy as np

try:
    data = np.load('../dataset/signLanguage-Dataset-15-WithStillImages.npy', allow_pickle=True)
    print(f"Data type: {type(data)}")
    if isinstance(data, np.ndarray):
        print(f"Shape: {data.shape}")
        if data.size > 0:
             print(f"First element sample: {data[0]}")
             # Check if it has labels and landmarks
             print(f"Values slice [1000:1010]: {data[0][1000:1010]}")
             print(f"Last 10 values: {data[0][-10:]}")
             print(f"Max value: {np.max(data[0])}")
             print(f"Unique values in last column: {np.unique(data[:, -1])}")
    else:
        print("Not an ndarray")
except Exception as e:
    print(f"Error: {e}")
