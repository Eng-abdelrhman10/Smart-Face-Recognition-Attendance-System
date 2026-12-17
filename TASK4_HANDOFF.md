# Task 4 handoff: evaluation and face recognition

## Model evaluation

- The best closed-set classifier is `Logistic_Regression.joblib` by macro F1.
- Test metrics: accuracy 0.7554, macro precision 0.7530, macro recall 0.6518, macro F1 0.6736.
- The comparison is in `reports/evaluation_results.csv`.
- Per-model classification reports are in `reports/classification_report.txt`.
- Confusion matrices are in `reports/confusion_matrix_*.png`; `confusion_matrix.png` is the best model's matrix.

## Face recognition module

- `face_recognition.py` uses DeepFace with ArcFace embeddings and RetinaFace detection configured in `arcface/arcface_config.json`.
- `recognize_face(image)` accepts an image path or an OpenCV BGR frame. It returns a dictionary with `name`, `known`, `similarity`, `distance`, `threshold`, and `message` when a face is detected.
- `register_person(name, image)` enrolls a reference face. The local registry is `arcface/registered_embeddings.pkl`; it is ignored by Git because it contains biometric embeddings.
- Install dependencies with `pip install -r requirements.txt`. DeepFace downloads its model weights on first use.

## Current test status and limits

- A small RetinaFace test accepted a registered face and rejected an unregistered face. Its observed unregistered distance was 0.9134.
- A later OpenCV trial rejected a known photo as a multiple-face image and accepted an unregistered photo. OpenCV is therefore not the configured detector.
- Several different George W. Bush images were accepted at threshold 0.37, with observed distances from 0.188 to 0.3629. Some images returned no embedding (`distance=N/A`) because the detector did not return exactly one face.
- Keep threshold 0.37 as provisional. It has not been calibrated across people and lighting conditions.
- The Logistic Regression model uses HOG/LBP + scaler + PCA. The ArcFace module uses a separate embedding pipeline. Do not feed ArcFace vectors to the HOG/LBP classifier.

## Integration note for Task 5

Task 5 can call `recognize_face(frame)` from the Streamlit app and show the returned name or unknown status. Student enrollment UI and attendance storage belong to Task 5. The app should choose one recognition pipeline and keep its preprocessing and model artifacts together.
