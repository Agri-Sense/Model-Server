import os 
import pickle
import numpy as np

from collections import Counter

def get_crop_prediction(data: list):
    models_dir = os.path.join(os.path.dirname(__file__), "..", "crop_models")
    if not os.path.exists(models_dir):
        return {"error": "Models directory not found"}
    
    predictions = []
    for model_file in os.listdir(models_dir):
        if model_file.endswith('.pkl'):
            model_path = os.path.join(models_dir, model_file)
            try:
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                pred = model.predict(np.array([data]))[0]
                predictions.append(pred)
            except Exception as e:
                print(f"Error loading model {model_file}: {e}")
    
    if not predictions:
        return {"error": "No models available for prediction"}
    
    # Get top 3 unique predictions sorted by count
    counts = Counter(predictions)
    top_3 = [crop for crop, count in counts.most_common(3)]
    
    return top_3
