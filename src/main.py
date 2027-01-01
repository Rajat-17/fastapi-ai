from fastapi import FastAPI
from src.utils.setting import settings

app = FastAPI()

@app.get("/")
async def root():
    return {"Hello": "World"}