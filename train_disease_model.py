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
from keras.models import Sequential
from keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout, BatchNormalization, Activation
from keras.optimizers import Adam
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split

DEFAULT_IMAGE_SIZE = (256, 256)
EPOCHS = 15
STEPS = 50
LR = 1e-3
BATCH_SIZE = 32
WIDTH = 256
HEIGHT = 256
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

def image augmentation(image):
    rotation_range = random() * 360
    zoom_range = random() * 0.2 + 0.9
    shear_range = random() * 0.2
    horizontal_flip = random() > 0.5
    
    datagen = ImageDataGenerator(
        rotation_range=rotation_range,
        zoom_range=zoom_range,
        shear_range=shear_range,
        horizontal_flip=horizontal_flip
    )
    image = np.expand_dims(image, axis=0)
    augmented_images = datagen.flow(image, batch_size=1)
    return next(augmented_images)[0]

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
            if image_directory.lower().endswith((".jpg", ".jpeg")):
                img = convert_image_to_array(image_directory)
                if img is not None and len(img) > 0:
                    image_list.append(img)
                    label_list.append(plant_disease_folder)
                    count += 1
        
    print("[INFO] Image loading completed")
    return np.array(image_list, dtype=np.float16) / 225.0, label_list

def build_model(n_classes):
    model = Sequential()
    inputShape = (HEIGHT, WIDTH, DEPTH)
    chanDim = -1
    
    model.add(Conv2D(32, (3, 3), padding="same", input_shape=inputShape))
    model.add(Activation("relu"))
    model.add(BatchNormalization(axis=chanDim))
    model.add(MaxPooling2D(pool_size=(3, 3)))
    model.add(Dropout(0.25))
    
    model.add(Conv2D(64, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(BatchNormalization(axis=chanDim))
    model.add(Conv2D(64, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(BatchNormalization(axis=chanDim))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    
    model.add(Conv2D(128, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(BatchNormalization(axis=chanDim))
    model.add(Conv2D(128, (3, 3), padding="same"))
    model.add(Activation("relu"))
    model.add(BatchNormalization(axis=chanDim))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    
    model.add(Flatten())
    model.add(Dense(1024))
    model.add(Activation("relu"))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    model.add(Dense(n_classes))
    model.add(Activation("softmax"))
    
    return model

def train_model(train_dir, output_dir):
    print("[INFO] Loading dataset...")
    X, y = load_dataset(train_dir, samples_per_class=50)
    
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
    model.summary()
    
    opt = Adam(lr=LR, decay=LR / EPOCHS)
    model.compile(loss="categorical_crossentropy", optimizer=opt, metrics=["accuracy"])
    
    augment = ImageDataGenerator()
    
    print("[INFO] Training network...")
    history = model.fit_generator(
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
