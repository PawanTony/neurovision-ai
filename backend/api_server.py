from fastapi import FastAPI, UploadFile
import numpy as np
from inference.predict_pipeline import run_pipeline

app = FastAPI()

@app.post("/analyze")
async def analyze(file: UploadFile):

    data = await file.read()

    image = np.frombuffer(data, dtype=np.float32)

    result = run_pipeline(image)

    return {
        "tumor_detected": True,
        "tumor_type": result["type"],
        "tumor_volume": float(result["volume"]),
        "future_growth": float(result["future_volume"])
    }