import logging
import os
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.database import engine, Base
from app.routers import auth, reports, clinical, ml, abdm
from app.services.alert_service import alert_hub

logger = logging.getLogger(__name__)

# Create tables in PostgreSQL
Base.metadata.create_all(bind=engine)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail fast on invalid PHI/security configuration before serving (no key
    # material is logged; a missing/malformed vault key stops startup).
    from app.core.key_management import get_key_provider
    from app.services.phi_gateway import external_llm_mode

    get_key_provider()
    external_llm_mode()

    # ML_PRELOAD trades a cold first inference for start-up work. Warming can train a head whose
    # artifact is missing, which takes minutes, so it runs off the event loop and a failure there
    # must not stop the app from serving: the registry reports such a model as "disabled".
    if settings.ML_PRELOAD:
        def _warm() -> None:
            from app.ml import registry
            loaded = registry.warm_all()
            logger.info("ML preload: %d/%d enabled models ready", sum(loaded.values()), len(loaded))

        threading.Thread(target=_warm, name="ml-preload", daemon=True).start()
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Production-grade AI web platform for medical report analysis, DPDP de-identification, BioClinicalBERT NER, and hybrid risk scoring.",
    lifespan=lifespan,
)

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API Routers
app.include_router(auth.router, prefix=settings.API_V1_STR)
app.include_router(reports.router, prefix=settings.API_V1_STR)
app.include_router(clinical.router, prefix=settings.API_V1_STR)
app.include_router(ml.router, prefix=settings.API_V1_STR)
app.include_router(abdm.router, prefix=settings.API_V1_STR)

@app.websocket("/ws/alerts/{doctor_id}")
async def websocket_alerts_endpoint(websocket: WebSocket, doctor_id: str):
    await alert_hub.connect(websocket, doctor_id)
    try:
        while True:
            data = await websocket.receive_text()
            # Heartbeat or client ping
    except WebSocketDisconnect:
        alert_hub.disconnect(websocket, doctor_id)

@app.get("/")
def root():
    return {
        "project": settings.PROJECT_NAME,
        "project_id": settings.PROJECT_ID,
        "version": settings.VERSION,
        "status": "operational",
        "docs": "/docs"
    }
