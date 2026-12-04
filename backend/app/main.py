import os
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.database import engine, Base
from app.routers import auth, reports, clinical
from app.services.alert_service import alert_hub

# Create tables in PostgreSQL
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Production-grade AI web platform for medical report analysis, DPDP de-identification, BioClinicalBERT NER, and hybrid risk scoring."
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
