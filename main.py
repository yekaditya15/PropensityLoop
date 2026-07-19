from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import text

from api.routes_admin import router as admin_router
from api.routes_analysis import router as analysis_router
from api.routes_experiments import router as experiments_router
from api.routes_tasks import router as tasks_router
from db import engine, init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


app = FastAPI(title="PropensityLoop", lifespan=lifespan)

app.include_router(experiments_router)
app.include_router(tasks_router)
app.include_router(analysis_router)
app.include_router(admin_router)


@app.get("/health")
async def health() -> dict:
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
