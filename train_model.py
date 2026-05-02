import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

def generate_dummy_data(num_samples=1000, img_size=(64, 64)):
    print(f"Generating {num_samples} dummy training images...")
    X = []
    y = []
    for _ in range(num_samples):
        # 0: Closed, 1: Open
        label = np.random.randint(0, 2)
        
        # Base image: gray background
        img = np.ones((img_size[0], img_size[1], 1), dtype=np.uint8) * 128
        
        center = (img_size[1]//2, img_size[0]//2)
        axes = (20, 10)
        
        if label == 1:
            # Open eye: Draw an ellipse (white sclera) and a dark circle (pupil)
            cv2.ellipse(img, center, axes, 0, 0, 360, 255, -1)
            cv2.circle(img, center, 5, 0, -1)
        else:
            # Closed eye: Just draw a dark line across
            cv2.line(img, (center[0]-20, center[1]), (center[0]+20, center[1]), 50, 3)
            
        X.append(img)
        y.append(label)
        
    X = np.array(X, dtype=np.float32) / 255.0
    y = np.array(y, dtype=np.int32)
    return X, y

def build_model(input_shape=(64, 64, 1)):
    # Ultra-lightweight CNN using Depthwise Separable Convolutions
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        layers.Conv2D(16, (3, 3), strides=(2, 2), padding='same', activation='relu'),
        layers.BatchNormalization(),
        
        layers.SeparableConv2D(32, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        
        layers.SeparableConv2D(64, (3, 3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(pool_size=(2, 2)),
        
        layers.GlobalAveragePooling2D(),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid') # Binary classification: 0=Closed, 1=Open
    ])
    return model

def main():
    X, y = generate_dummy_data(1000)
    
    model = build_model()
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    print("Model summary:")
    model.summary()
    
    print("Training model...")
    model.fit(X, y, epochs=5, batch_size=32, validation_split=0.2)
    
    # Save as TFLite
    print("Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    # Enable optimizations for size and speed
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    tflite_path = "drowsiness_model.tflite"
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
        
    model_size = os.path.getsize(tflite_path) / (1024 * 1024)
    print(f"Model saved to {tflite_path}")
    print(f"TFLite Model Size: {model_size:.2f} MB (Target: < 50MB)")

if __name__ == "__main__":
    main()
