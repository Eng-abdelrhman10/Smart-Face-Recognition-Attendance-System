# Face recognition project

The repository contains two separate recognition pipelines:

1. **HOG/LBP classifier:** preprocessing, feature extraction, PCA, five scikit-learn models, and held-out evaluation.
2. **ArcFace recognition:** enrolls face embeddings and rejects faces whose cosine distance exceeds a threshold.

Do not pass ArcFace embeddings to the HOG/LBP classifier. The first pipeline is a closed-set classifier for identities in its training data. ArcFace can recognize a newly enrolled person by adding that person's embedding to its local registry.

## Setup

Use Python 3.12 or another Python version supported by the installed dependencies. From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

DeepFace downloads ArcFace and detector weights the first time it runs. Keep those weights in the local DeepFace cache; they are not project source files.

## HOG/LBP training and evaluation

The LFW zip, extracted images, generated feature arrays, transformers, and trained models are stored with Git LFS. Install Git LFS before cloning, then fetch the LFS content:

```powershell
git lfs install
git lfs pull
python data_cleaning_preprocessing.py
python feature_extraction.py
python model_training.py
python model_evaluation.py
```

The preprocessing command uses the included zip by default; pass `--zip-path` if it is stored elsewhere. Reports and confusion matrices are written to `reports/`.

## ArcFace module

`face_recognition.py` exports:

- `register_person(name, image)`: add an enrollment image for a person.
- `recognize_face(image)`: return the recognized name or an unknown/no-face result.

`image` can be a path or an OpenCV BGR NumPy frame. The config uses RetinaFace for detection; it is slower on CPU than OpenCV but performed better in the small project sample. Changing the detector requires re-enrolling faces. The threshold is provisional and should be calibrated on representative known and unknown images. The registry file configured in `arcface/arcface_config.json` contains biometric embeddings and is ignored by Git; do not publish real people's embeddings without permission.

Manual test helpers are `test_face_recognition.py` and `calibrate_face_threshold.py`. The latter writes per-image results to `reports/threshold_calibration.csv`, including partial progress if interrupted.

## Team boundary

There is no Streamlit `app.py` in this repository yet. The Streamlit interface, student registration form, attendance database, and attendance reports belong to the application integration task.
