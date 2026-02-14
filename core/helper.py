from PIL import Image
from io import BytesIO
import numpy as np

DEFAULT_IMAGE_SIZE = (128, 128)

def load_image_into_numpy_array(data):
    try:
        img = Image.open(BytesIO(data))
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img = img.resize(DEFAULT_IMAGE_SIZE)
        return np.array(img)
    except Exception as e:
        print(f"Error loading image: {e}")
        raise
