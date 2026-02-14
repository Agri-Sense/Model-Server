"""
Plant Disease Detection Model Training Script
Based on CNN architecture from the blog post
Dataset: New Plant Diseases Dataset (NPDD)
"""

import os
import cv2
import pickle
import numpy as np
from random import random
from os import listdir
from os.path import isfile, join

from keras.preprocessing.image import ImageDataGenerator, img_to_array
from keras.models import Sequential, Model
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout, BatchNormalization, Activation, GlobalAveragePooling2D
from keras.applications import MobileNetV2
from keras.optimizers import Adam
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split

DEFAULT_IMAGE_SIZE = (224, 224) # MobileNetV2 default
EPOCHS = 20
LR = 1e-4 # Lower LR for fine-tuning
BATCH_SIZE = 32
WIDTH = 224
HEIGHT = 224
DEPTH = 3

def convert_image_to_array(image_dir, DEFAULT_IMAGE_SIZE=DEFAULT_IMAGE_SIZE):
    try:
        image = cv2.imread(image_dir)
        if image is not None:
            image = cv2.resize(image, DEFAULT_IMAGE_SIZE)
            return img_to_array(image)
        else:
            return np.array([])
    except Exception as e:
        print(f"Error: {e}")
        return None

def load_dataset(train_dir, samples_per_class=100):
    image_list, label_list = [], []
    
    print("[INFO] Loading images...")
    plant_disease_folder_list = listdir(train_dir)
    
    for plant_disease_folder in plant_disease_folder_list:
        print(f"[INFO] Processing {plant_disease_folder}...")
        plant_disease_image_list = listdir(f"{train_dir}/{plant_disease_folder}/")
        
        count = 0
        for image in plant_disease_image_list:
            if count >= samples_per_class:
                break
            image_directory = f"{train_dir}/{plant_disease_folder}/{image}"
            if image_directory.lower().endswith((".jpg", ".jpeg", ".png")):
                img = convert_image_to_array(image_directory)
                if img is not None and len(img) > 0:
                    image_list.append(img)
                    label_list.append(plant_disease_folder)
                    count += 1
        
    print("[INFO] Image loading completed")
    # Fixed normalization from 225 to 255
    return np.array(image_list, dtype=np.float32) / 255.0, label_list

def build_model(n_classes):
    # Load MobileNetV2 with pre-trained ImageNet weights
    baseModel = MobileNetV2(weights="imagenet", include_top=False,
                            input_shape=(HEIGHT, WIDTH, DEPTH))
    
    # Construct the head of the model that will be placed on top of the base model
    headModel = baseModel.output
    headModel = GlobalAveragePooling2D()(headModel)
    headModel = Dense(512, activation="relu")(headModel)
    headModel = Dropout(0.5)(headModel)
    headModel = Dense(n_classes, activation="softmax")(headModel)
    
    # Place the head FC model on top of the base model
    model = Model(inputs=baseModel.input, outputs=headModel)
    
    # Freeze the base model layers (optional, but good for initial fine-tuning)
    for layer in baseModel.layers:
        layer.trainable = False
        
    return model

def train_model(train_dir, output_dir):
    print("[INFO] Loading dataset...")
    X, y = load_dataset(train_dir, samples_per_class=150) # Increased samples
    
    print(f"[INFO] Total images: {len(X)}")
    print(f"[INFO] Labels: {set(y)}")
    
    label_binarizer = LabelBinarizer()
    image_labels = label_binarizer.fit_transform(y)
    n_classes = len(label_binarizer.classes_)
    
    print(f"[INFO] Total classes: {n_classes}")
    
    pickle.dump(label_binarizer, open(os.path.join(output_dir, 'plant_disease_label_transform.pkl'), 'wb'))
    
    (x_train, x_test, y_train, y_test) = train_test_split(
        X, image_labels, test_size=0.2, random_state=42
    )
    
    print("[INFO] Building model...")
    model = build_model(n_classes)
    
    opt = Adam(lr=LR)
    model.compile(loss="categorical_crossentropy", optimizer=opt, metrics=["accuracy"])
    
    # Active data augmentation
    augment = ImageDataGenerator(
        rotation_range=25, 
        width_shift_range=0.1,
        height_shift_range=0.1, 
        shear_range=0.2, 
        zoom_range=0.2,
        horizontal_flip=True, 
        fill_mode="nearest"
    )
    
    print("[INFO] Training network...")
    model.fit(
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
    return model, label_binarizer

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Path to training data directory')
    parser.add_argument('--output', default='disease_models', help='Output directory for model')
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    train_model(args.data, args.output)
