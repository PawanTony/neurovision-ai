import numpy as np

def normalize(image):
    return (image - np.mean(image)) / (np.std(image) + 1e-8)