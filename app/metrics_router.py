# app/metrics_router.py

import os
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

# 🔥 Always resolve absolute path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

METRICS_PATH = os.getenv(
    "METRICS_LOG_PATH",
    os.path.join(BASE_DIR, "metrics_log.csv")
)

router = APIRouter(prefix="/metrics", tags=["metrics"])


@router.get("/download")
def download_metrics():
    """Download the metrics log as a CSV file."""

    print("📥 Downloading CSV from:", METRICS_PATH)

    if not os.path.exists(METRICS_PATH) or os.path.getsize(METRICS_PATH) == 0:
        raise HTTPException(
            status_code=404,
            detail="metrics_log.csv not found or empty."
        )

    return FileResponse(
        METRICS_PATH,
        media_type="text/csv",
        filename="metrics_log.csv",
    )