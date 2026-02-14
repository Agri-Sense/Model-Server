"""
Fast Plant Disease Detection Model Training
Simplified CNN for quick testing
"""

import os
import cv2
import pickle
import numpy as np
from random import random, choice
from os import listdir
from os.path import isfile, join
import shutil

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split

DEFAULT_IMAGE_SIZE = (128, 128)  # Smaller images for faster training
EPOCHS = 5
LR = 1e-3
BATCH_SIZE = 16

def convert_image_to_array(image_dir):
    try:
        image = cv2.imread(image_dir)
        if image is not None:
            image = cv2.resize(image, DEFAULT_IMAGE_SIZE)
            return img_to_array(image)
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None

def load_fast_dataset(train_dir, samples_per_class=30):
    image_list, label_list = [], []
    
    print("[INFO] Loading images...")
    plant_disease_folder_list = listdir(train_dir)
    
    for plant_disease_folder in plant_disease_folder_list:
        folder_path = f"{train_dir}/{plant_disease_folder}"
        if not os.path.isdir(folder_path):
            continue
            
        print(f"[INFO] Processing {plant_disease_folder}...")
        try:
            plant_disease_image_list = listdir(folder_path)
        except:
            continue
        
        count = 0
        for image in plant_disease_image_list:
            if count >= samples_per_class:
                break
            image_directory = f"{folder_path}/{image}"
            if image_directory.lower().endswith((".jpg", ".jpeg", ".png")):
                img = convert_image_to_array(image_directory)
                if img is not None:
                    image_list.append(img)
                    label_list.append(plant_disease_folder)
                    count += 1
        
    print(f"[INFO] Loaded {len(image_list)} images")
    return np.array(image_list, dtype=np.float32) / 255.0, label_list

def build_simple_model(n_classes):
    model = Sequential([
        Conv2D(16, (3, 3), activation='relu', input_shape=(128, 128, 3)),
        MaxPooling2D(2, 2),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dropout(0.5),
        Dense(128, activation='relu'),
        Dense(n_classes, activation='softmax')
    ])
    return model

def train_fast(train_dir, output_dir):
    print("[INFO] Loading dataset...")
    X, y = load_fast_dataset(train_dir, samples_per_class=30)
    
    if len(X) == 0:
        print("[ERROR] No images loaded!")
        return
    
    label_binarizer = LabelBinarizer()
    image_labels = label_binarizer.fit_transform(y)
    n_classes = len(label_binarizer.classes_)
    
    print(f"[INFO] Total classes: {n_classes}")
    print(f"[INFO] Classes: {label_binarizer.classes_}")
    
    os.makedirs(output_dir, exist_ok=True)
    pickle.dump(label_binarizer, open(os.path.join(output_dir, 'plant_disease_label_transform.pkl'), 'wb'))
    
    (x_train, x_test, y_train, y_test) = train_test_split(
        X, image_labels, test_size=0.2, random_state=42
    )
    
    print("[INFO] Building model...")
    model = build_simple_model(n_classes)
    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()
    
    augment = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True
    )
    
    print("[INFO] Training network...")
    history = model.fit(
        augment.flow(x_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(x_test, y_test),
        steps_per_epoch=len(x_train) // BATCH_SIZE,
        epochs=EPOCHS,
        verbose=1
    )
    
    print("[INFO] Calculating model accuracy...")
    scores = model.evaluate(x_test, y_test)
    print(f"Test Accuracy: {scores[1]*100:.2f}%")
    
    print("[INFO] Saving model...")
    model.save(os.path.join(output_dir, 'dis_classify.h5'))
    
    print("[INFO] Training complete!")
    print(f"[INFO] Model saved to {output_dir}/dis_classify.h5")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Path to training data directory')
    parser.add_argument('--output', default='disease_models', help='Output directory')
    args = parser.parse_args()
    
    train_fast(args.data, args.output)
