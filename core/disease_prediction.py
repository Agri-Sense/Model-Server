import numpy as np 
import os
import pickle
from tensorflow import keras
from PIL import Image

MODEL_PATH = os.environ.get('DISEASE_MODEL_PATH', os.path.join(os.path.dirname(__file__), '..', 'disease_models', 'dis_classify.h5'))
LABEL_PATH = os.environ.get('DISEASE_LABEL_PATH', os.path.join(os.path.dirname(__file__), '..', 'disease_models', 'plant_disease_label_transform.pkl'))

model = None
label_binarizer = None

try:
    if os.path.exists(MODEL_PATH):
        model = keras.models.load_model(MODEL_PATH)
        print(f"Disease model loaded from {MODEL_PATH}")
    else:
        print(f"Disease model not found at {MODEL_PATH}")
except Exception as e:
    print(f"Error loading disease model: {e}")

try:
    if os.path.exists(LABEL_PATH):
        label_binarizer = pickle.load(open(LABEL_PATH, 'rb'))
        print(f"Disease labels loaded from {LABEL_PATH}")
except Exception as e:
    print(f"Error loading label binarizer: {e}")

def get_disease_prediction(image):
    if model is None:
        return {"error": "Model not loaded"}
    
    # The model was trained with 128x128 images
    # Resize if needed
    if image.shape[0] != 128 or image.shape[1] != 128:
        img = Image.fromarray(image)
        img = img.resize((128, 128))
        image = np.array(img)
    
    np_image = np.array(image, dtype=np.float32) / 255.0
    np_image = np.expand_dims(np_image, 0)
    
    predictions = model.predict(np_image)
    predicted_class = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_class])
    
    if label_binarizer is not None:
        disease_name = label_binarizer.classes_[predicted_class]
    else:
        disease_name = f"Class_{predicted_class}"
    
    return {
        "disease": disease_name,
        "confidence": confidence,
        "class_id": int(predicted_class)
    }
