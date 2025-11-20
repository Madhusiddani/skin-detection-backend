# -----------------------------
# Simple CNN Skin Disease Detection Model
# Auto-generates dummy dataset and trains model
# -----------------------------

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image
import shutil

# -----------------------------
# Step 1: Generate Dummy Dataset
# -----------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, "temp_dataset")
MODEL_DIR = os.path.join(SCRIPT_DIR, "ml_model")
MODEL_PATH = os.path.join(MODEL_DIR, "optimized_skin_detection_model.h5")
CLASS_INDICES_PATH = os.path.join(MODEL_DIR, "class_indices.json")

# Clean up old dataset if exists
if os.path.exists(DATASET_DIR):
    shutil.rmtree(DATASET_DIR)

# Create class directories
CLASSES = ["melanoma", "nevus", "seborrheic_keratosis"]
NUM_IMAGES_PER_CLASS = 20
IMG_SIZE = 224

print("Generating dummy dataset...")
for class_name in CLASSES:
    class_dir = os.path.join(DATASET_DIR, class_name)
    os.makedirs(class_dir, exist_ok=True)
    
    for i in range(NUM_IMAGES_PER_CLASS):
        # Generate random colored patches with different patterns per class
        if class_name == "melanoma":
            # Darker, irregular patterns
            img_array = np.random.randint(50, 150, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        elif class_name == "nevus":
            # Medium tones, smoother
            img_array = np.random.randint(100, 200, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:  # seborrheic_keratosis
            # Lighter, more uniform
            img_array = np.random.randint(150, 255, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        
        # Add some texture
        noise = np.random.randint(-20, 20, (IMG_SIZE, IMG_SIZE, 3), dtype=np.int16)
        img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        img = Image.fromarray(img_array)
        img_path = os.path.join(class_dir, f"{class_name}_{i:03d}.png")
        img.save(img_path)

print(f"Generated {len(CLASSES)} classes with {NUM_IMAGES_PER_CLASS} images each")

# -----------------------------
# Step 2: Create Class Indices Mapping
# -----------------------------

class_indices = {class_name: idx for idx, class_name in enumerate(CLASSES)}
os.makedirs(MODEL_DIR, exist_ok=True)

with open(CLASS_INDICES_PATH, 'w') as f:
    json.dump(class_indices, f, indent=2)

print(f"Class indices saved to {CLASS_INDICES_PATH}")

# -----------------------------
# Step 3: Data Augmentation
# -----------------------------

train_datagen = ImageDataGenerator(
    rescale=1.0/255.0,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=8,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=8,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print(f"Found {train_generator.num_classes} classes")
print(f"Training samples: {train_generator.samples}")
print(f"Validation samples: {val_generator.samples}")

# -----------------------------
# Step 4: Build Simple CNN Model
# -----------------------------

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),
    
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(CLASSES), activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -----------------------------
# Step 5: Train Model
# -----------------------------

print("\nStarting training...")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=10,
    verbose=1
)

# -----------------------------
# Step 6: Save Model
# -----------------------------

os.makedirs(MODEL_DIR, exist_ok=True)
model.save(MODEL_PATH)
print(f"\nModel saved to {MODEL_PATH}")

# Clean up temporary dataset
shutil.rmtree(DATASET_DIR)
print("Temporary dataset cleaned up")

print("\n✅ Training complete!")
print(f"Model: {MODEL_PATH}")
print(f"Class indices: {CLASS_INDICES_PATH}")

