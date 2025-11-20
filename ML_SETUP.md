# ML Model Integration Guide

## 1. Python dependencies
- Install Python 3.9+ and create/activate a virtual environment.
- Install required libraries:
  ```
  pip install tensorflow numpy pillow scikit-learn matplotlib
  ```

## 2. Train EfficientNetB0 model
1. Place your dataset ZIP at `/content/archive.zip` when running in your preferred environment (e.g., Google Colab).
2. Run the training script from the backend folder:
   ```
   cd backend
   python train_model.py
   ```
3. After training, the script saves `optimized_skin_detection_model.h5` in the current working directory.

## 3. Prepare artifacts for inference
- Copy `optimized_skin_detection_model.h5` into `backend/ml_model/`.
- (Optional) Create `backend/ml_model/class_indices.json` containing the `train_generator.class_indices` mapping so predictions return human-readable labels. Example:
  ```json
  {
    "melanoma": 0,
    "nevus": 1,
    "seborrheic_keratosis": 2
  }
  ```

## 4. Run backend inference
- Install Node dependencies (from backend directory):
  ```
  npm install
  ```
- Ensure Python is accessible on the backend host (set `PYTHON` env var if needed).
- Start the backend server:
  ```
  npm run dev
  ```
- Use `POST /predict` with multipart form-data (`image` field) to obtain model predictions powered by the TensorFlow `.h5` file.


