import json
import os
import sys
import traceback
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "optimized_skin_detection_model.h5")
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "class_indices.json")
IMG_SIZE = 224


def load_class_labels():
    """Load class indices mapping from JSON file."""
    if not os.path.exists(CLASS_INDICES_PATH):
        return None
    
    with open(CLASS_INDICES_PATH, 'r', encoding='utf-8') as f:
        class_indices = json.load(f)
    
    # Invert mapping: {class_name: index} -> [class_name0, class_name1, ...]
    if isinstance(class_indices, dict):
        inverted = {int(v): k for k, v in class_indices.items()}
        return [inverted[idx] for idx in sorted(inverted.keys())]
    
    return None


def prepare_image(image_path):
    """Preprocess image for model input."""
    with Image.open(image_path) as img:
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        array = np.array(img, dtype=np.float32)
    
    # Normalize to [0, 1]
    array = array / 255.0
    array = np.expand_dims(array, axis=0)
    return array


def predict(image_path):
    """Load model and predict class for given image."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Please run train_model.py first."
        )
    
    # Load model
    model = load_model(MODEL_PATH)
    
    # Preprocess image
    processed = prepare_image(image_path)
    
    # Predict
    predictions = model.predict(processed, verbose=0)
    
    # Get top prediction
    class_idx = int(np.argmax(predictions, axis=1)[0])
    confidence = float(predictions[0][class_idx])
    
    # Get class name
    class_labels = load_class_labels()
    predicted_class = (
        class_labels[class_idx] 
        if class_labels and class_idx < len(class_labels)
        else f"class_{class_idx}"
    )
    
    return {
        "class": predicted_class,
        "confidence": confidence
    }


def main():
    try:
        if len(sys.argv) < 2:
            raise ValueError("Image path argument is required.")
        
        image_path = sys.argv[1]
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image path '{image_path}' does not exist.")
        
        prediction = predict(image_path)
        print(json.dumps({"success": True, "prediction": prediction}))
        
    except Exception as exc:
        error_payload = {
            "success": False,
            "error": str(exc),
            "trace": traceback.format_exc()
        }
        print(json.dumps(error_payload))
        sys.exit(1)


if __name__ == "__main__":
    main()

