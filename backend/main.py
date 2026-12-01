from pathlib import Path
import os, io, tempfile, re, gc, shutil
import numpy as np
import pandas as pd
import mne
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model

MODEL_PATH = Path(__file__).resolve().parent / "models" / "p300_best_eegnet_fixed.keras"
THRESHOLD = 0.40
DECISION_WINDOW_SEC = 1.5
# The model Target probability is the single confidence/percentage score used by the novelty.
# Candidates first pass THRESHOLD; the highest confidence percentage wins.
CONFIDENCE_DEFINITION = "model Target probability expressed as confidence percentage"

SFREQ = 256
RAW_SFREQ = 2048
TMIN, TMAX = -0.2, 0.8

CHANNELS = ["Fp1","AF3","F7","F3","FC1","FC5","T7","C3","CP1","CP5","P7","P3",
            "Pz","PO3","O1","Oz","O2","PO4","P4","P8","CP6","CP2","C4","T8",
            "FC6","FC2","F4","F8","AF4","Fp2","Fz","Cz"]

# NOVELTY: each 1.5-second window selects its highest-confidence accepted Target.
SUPPORTED_COMMANDS = ["LIGHT ON", "TELEPHONE ON", "WINDOW OPEN", "DOOR OPEN", "TV ON", "RADIO ON"]
COMMAND_TARGET_NAMES = ["Light", "Telephone", "Window", "Door", "TV", "Radio"]
# Map uploaded run numbers to the six existing NeuroHome devices.
# This prevents an undefined RUN_COMMANDS reference when an events file only
# contains Target/NonTarget labels and the appliance identity comes from run.
RUN_COMMANDS = {run: SUPPORTED_COMMANDS[run % len(SUPPORTED_COMMANDS)] for run in range(19)}

def extract_run_number(*filenames):
    for filename in filenames:
        m = re.search(r"(?:^|[_\-])run[-_]?([0-9]+)(?:[_\-.]|$)", str(filename), re.I)
        if m:
            return int(m.group(1))
    return None

app = FastAPI(title="NeuroHome P300 API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])
model = None

@app.on_event("startup")
def startup():
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found: {MODEL_PATH}")
    model = load_model(MODEL_PATH, compile=False)

@app.get("/")
def root():
    return {"name":"NeuroHome P300 API","status":"online"}

@app.get("/health")
def health():
    return {"status":"healthy","model":MODEL_PATH.name,"threshold":THRESHOLD,
            "percentage_definition":"model Target probability expressed as percentage",
            "confidence_definition":CONFIDENCE_DEFINITION,
            "channels":32,"training_window":"100-700 ms","sampling_rate":SFREQ,"decision_window_sec":DECISION_WINDOW_SEC}

def model_input(epoch):
    start, end = 26, 180
    x = epoch[:, start:end]
    if x.shape != (32, 154):
        raise ValueError(f"Model input window has shape {x.shape}; expected (32, 154)")
    x = (x - x.mean()) / (x.std() + 1e-6)
    return x.astype(np.float32)[None, :, :, None]

def normalize_command(value):
    """Extract a supported smart-home command from an event label."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip().lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    if not s:
        return None

    # Exact forms first.
    aliases = {
        "light on":"LIGHT ON", "lights on":"LIGHT ON", "lamp on":"LIGHT ON",
        "light off":"LIGHT OFF", "lights off":"LIGHT OFF", "lamp off":"LIGHT OFF",
        "tv on":"TV ON", "tv off":"TV OFF", "television on":"TV ON", "television off":"TV OFF",
        "telephone on":"TELEPHONE ON", "telephone off":"TELEPHONE OFF", "phone on":"TELEPHONE ON", "phone off":"TELEPHONE OFF",
        "door open":"DOOR OPEN", "open door":"DOOR OPEN",
        "door close":"DOOR CLOSE", "close door":"DOOR CLOSE",
        "radio on":"RADIO ON", "radio off":"RADIO OFF",
        "window open":"WINDOW OPEN", "window close":"WINDOW CLOSE",
    }
    if s in aliases:
        return aliases[s]

    # Also handle labels such as LIGHT_ON, target_light_on, Light-On-Target,
    # or other event labels that contain the appliance/action pair.
    words = set(s.split())