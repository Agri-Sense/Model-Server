import os
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, UploadFile
from core.crop_prediction import get_crop_prediction
from core.disease_prediction import get_disease_prediction
from core.helper import load_image_into_numpy_array

app = FastAPI()

ALLOWED_ORIGINS = os.environ.get('ALLOWED_ORIGINS', 'http://localhost:5173,http://localhost:5000').split(',')

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/maris")
async def maris():
    return "chaina"

@app.get("/pred/{n}/{p}/{k}/{temp}/{hum}/{ph}/{rain}")
async def pred(n:float,p:float,k:float, temp:float, hum:float, ph:float, rain:float):
    result = get_crop_prediction([n,p,k, temp, hum, ph, rain])
    if isinstance(result, dict) and "error" in result:
        return result
    return {
        "recommended_crop": result[0] if result else None,
        "recommendations": result
    }

@app.post("/disease/")
async def disease(file: UploadFile):
    try:
        image = load_image_into_numpy_array(await file.read())
        result = get_disease_prediction(image)
        return result
    except Exception as e:
        return {"error": str(e)}

