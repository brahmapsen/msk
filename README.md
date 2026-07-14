# Motion MSK Prototype

A runnable proof of concept for camera-based movement analysis using:

- OpenCV for video decoding and annotated output
- MediaPipe Pose for 33 body landmarks
- FastAPI for a scalable analysis API
- Streamlit for a demonstration UI
- Rule-based biomechanics features for squat repetition counting and movement flags

## What the demo does

1. Accepts a front-view or side-view squat video.
2. Detects body landmarks frame by frame.
3. Calculates knee, hip, and trunk angles.
4. Counts squat repetitions.
5. Estimates left/right knee-angle asymmetry.
6. Flags potentially notable patterns.
7. Produces an annotated MP4 and JSON report.

This is a coaching and product-validation prototype. It is not a medical device and does not diagnose injury.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt

uv run uvicorn app.api:app --reload --port 8000
```

In another terminal:

```bash
uv run streamlit run app/ui.py
```

Open the Streamlit URL, normally http://localhost:8501.

## API test

```bash
curl -X POST http://localhost:8000/analyze/squat   -F "file=@sample_squat.mp4"   -F "view=front"
```

## Docker

```bash
docker compose up --build
```

Then open http://localhost:8501.

## Recommended filming protocol

- Entire body visible, including feet.
- Camera stationary.
- Good lighting and contrasting clothing.
- Approximately 8–12 feet from the participant.
- Front view for left/right asymmetry.
- Side view for trunk and sagittal-plane angles.
- Five controlled repetitions.

## Production roadmap

- Add movement protocols: overhead squat, single-leg squat, lunge, shoulder mobility, gait.
- Store raw landmarks and versioned feature calculations.
- Add clinician/coach labels and train temporal classifiers.
- Add organization, facility, athlete/client, session, consent, and audit models.
- Add mobile inference using MediaPipe Tasks or an Apple Vision/Core ML pipeline.
- Validate reliability against expert raters and, where appropriate, instrumented reference measurements.
