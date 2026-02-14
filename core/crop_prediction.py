import os 
import pickle
import numpy as np

def get_crop_prediction(data: list):
    models_dir = "crop_models"
    if not os.path.exists(models_dir):
        return {"error": "Models directory not found"}
    
    prediction = []
    for model_file in os.listdir(models_dir):
        if model_file.endswith('.pkl'):
            model_path = os.path.join(models_dir, model_file)
            try:
                model = pickle.load(open(model_path, 'rb'))
                prediction.append(model.predict(np.array([data]))[0])
            except Exception as e:
                print(f"Error loading model {model_file}: {e}")
    
    if not prediction:
        return {"error": "No models available for prediction"}
    
    return most_frequent(prediction)

def most_frequent(lst):
    return max(set(lst), key=lst.count)
