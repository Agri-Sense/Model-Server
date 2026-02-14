"""
Quick test with synthetic data to verify the pipeline works
Then you can train with real dataset
"""

import os
import numpy as np
import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelBinarizer

# Disease classes (38 classes)
DISEASE_CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry___Powdery_mildew", "Cherry___healthy",
    "Corn___Cercospora_leaf_spot", "Corn___Common_rust", "Corn___Northern_Leaf_Blight", "Corn___healthy",
    "Grape___Black_rot", "Grape___Esca", "Grape___Leaf_blight", "Grape___healthy",
    "Orange___Haunglongbing", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper_bell___Bacterial_spot", "Pepper_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites",
    "Tomato___Target_Spot", "Tomato___Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

def create_synthetic_data(samples_per_class=20):
    """Create synthetic images for testing"""
    np.random.seed(42)
    images = []
    labels = []
    
    for class_idx, class_name in enumerate(DISEASE_CLASSES):
        for _ in range(samples_per_class):
            # Create random colored image (128x128x3)
            img = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
            # Add some pattern based on class
            img = (img + class_idx * 10) % 256
            images.append(img.astype(np.float32) / 255.0)
            labels.append(class_idx)
    
    return np.array(images), np.array(labels)

def build_quick_model(n_classes):
    model = Sequential([
        Conv2D(16, (3, 3), activation='relu', input_shape=(128, 128, 3)),
        MaxPooling2D(2, 2),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dense(n_classes, activation='softmax')
    ])
    return model

def train_quick(output_dir='disease_models'):
    print("[INFO] Creating synthetic dataset...")
    X, y = create_synthetic_data(samples_per_class=20)
    
    print(f"[INFO] Total images: {len(X)}")
    print(f"[INFO] Total classes: {len(DISEASE_CLASSES)}")
    
    # Save label binarizer
    label_binarizer = LabelBinarizer()
    label_binarizer.classes_ = np.array(DISEASE_CLASSES)
    os.makedirs(output_dir, exist_ok=True)
    pickle.dump(label_binarizer, open(os.path.join(output_dir, 'plant_disease_label_transform.pkl'), 'wb'))
    
    # Split data
    from sklearn.model_selection import train_test_split
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    y_train = to_categorical(y_train, num_classes=len(DISEASE_CLASSES))
    y_test = to_categorical(y_test, num_classes=len(DISEASE_CLASSES))
    
    print("[INFO] Building model...")
    model = build_quick_model(len(DISEASE_CLASSES))
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()
    
    print("[INFO] Training (quick test)...")
    model.fit(x_train, y_train, epochs=3, batch_size=16, validation_data=(x_test, y_test), verbose=1)
    
    print("[INFO] Saving model...")
    model.save(os.path.join(output_dir, 'dis_classify.h5'))
    
    print("[✓] Quick model trained and saved!")
    print(f"[INFO] Model: {output_dir}/dis_classify.h5")
    print(f"[INFO] Labels: {output_dir}/plant_disease_label_transform.pkl")
    print("\n[INFO] Now train with real data using:")
    print("  python train_fast.py --data /path/to/real/dataset --output disease_models")

if __name__ == "__main__":
    train_quick()
