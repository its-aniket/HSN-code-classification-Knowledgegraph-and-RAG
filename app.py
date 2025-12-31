import fastapi as FastAPI



app = FastAPI.FastAPI()

@app.get("/query_hsn")
async def query_hsn(hsn_code: str):
    