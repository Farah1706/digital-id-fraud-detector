# Digital ID Fraud Detector

Built for Phase Two of the School of Cyber Defense CTF 2026 (Dubai Electronic Security Center).
The project scored 91/100, with full marks for the technical part.

A local web app that reviews an identity-verification attempt and decides **ALLOW**, **STEP-UP** or **BLOCK**.
It combines several checks instead of trusting one model:

- **Document check:** a ResNet-18 model trained to spot forged ID documents, plus exact reuse detection by SHA-256
- **Face match:** compares the selfie with the document photo (FaceNet)
- **Live camera check:** asks the user for a random sequence of head movements in the browser
- **Account history:** credential-stuffing and synthetic-identity signals

The document model can only raise a warning on its own; it cannot block a user without other evidence.

## Results (validation set, 255 attempts)

| Measure | Result |
|---|---|
| Attacks stopped (STEP-UP or BLOCK) | 84 of 95 |
| Genuine users wrongly flagged | 0 of 160 |

Full numbers: [results/release_metrics.json](results/release_metrics.json)

## Run (Windows, Python 3.11 or 3.12)

```powershell
.\SETUP_WINDOWS.bat
python -m model.precache_facenet
.\RUN_APP.bat
```

Then open http://127.0.0.1:8501. Tests: `python -m pytest -q`

The SIDTD document images used for training and replay are not included (about 1.3 GB, separate licence),
so the Replay page needs them added to `release_fixtures/`.

## Project layout
| Folder | Contents |
|---|---|
| `app.py`, `ui.py` | Streamlit web app |
| `pipeline.py` | Runs every check and combines the results into one decision |
| `detectors/` | Document, face, liveness, credential-stuffing and synthetic-identity checks, risk engine |
| `model/` | Document model training, evaluation and the trained ResNet-18 weights |
| `evaluation/` | Replay of the validation traffic and the metrics |
| `simulator/` | Generates the test traffic of genuine users and attacks |
| `db/`, `schema.sql` | SQLite storage for attempts and decisions |
| `tests/` | pytest suite |

## Tools
Python, PyTorch, Streamlit, SQLite, scikit-learn, pytest
