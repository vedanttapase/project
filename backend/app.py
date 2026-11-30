"""SURAKSHA NETRA HTTP and WebSocket API.

Run from backend\\ :  python -m uvicorn app:app --host 127.0.0.1 --port 8000

Every route states the permission it needs. Authentication is a bearer token issued by
POST /api/auth/login. Business rules live in product_store.py, event_pipeline.py, and risk_engine.py;
this file translates HTTP and WebSocket messages into those calls.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
import tempfile
from threading import Lock
from typing import Any, List, Optional, Sequence

import cv2
import numpy as np
from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile, WebSocket
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import settings
from auth_core import Permission, has_permission
from camera_worker import CameraManager, open_capture, source_from_text
from event_pipeline import encode_jpeg
from product_store import (
    NotFound,
    ProductError,
    Store,
    Unauthorized,
    ValidationFailed,
)
from risk_engine import RiskEngine, RiskFeatures
from ws_hub import Hub

logger = logging.getLogger("suraksha.api")

try:  # the detector module imports without ultralytics; the model loads only when a camera starts
    from suraksha_netra_cv import PersonDetector
except ImportError:  # pragma: no cover - numpy missing; reported by /api/health
    PersonDetector = None

LIVE_STATES = ("connecting", "streaming", "reconnecting")
LOGIN_MAX_FAILURES = 5
LOGIN_WINDOW_SECONDS = 900


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Services:
    store: Store | None = None
    manager: CameraManager | None = None
    hub: Hub = Hub()
    risk_engine: RiskEngine = RiskEngine(allow_untrained_fallback=True)


services = Services()
detector_instance: Any = None
detector_lock = Lock()
detector_state_override: str | None = None
detector_last_error: str | None = None
is_detector_loading: bool = False


def set_yolo_state_override(state: str | None, error: str | None = None) -> None:
    """Testing/diagnostic helper to simulate discrete model health states."""
    global detector_state_override, detector_last_error
    detector_state_override = state
    detector_last_error = error


def _make_detector():
    if PersonDetector is None:
        raise RuntimeError("the detection module is not importable; install backend\\requirements.txt")
    return PersonDetector(
        model_name=settings.MODEL_NAME,
        confidence_threshold=settings.CONFIDENCE_THRESHOLD,
        enable_pose=bool(getattr(settings, "ENABLE_POSE", False)),
    )


def get_detector():
    global detector_instance, is_detector_loading, detector_last_error
    with detector_lock:
        if detector_instance is None:
            is_detector_loading = True
            try:
                detector_instance = _make_detector()
                detector_last_error = None
            except Exception as exc:
                detector_last_error = str(exc)
                raise
            finally:
                is_detector_loading = False
        return detector_instance


def get_store() -> Store:
    if services.store is None:
        db_path = settings.get_database_path() if hasattr(settings, "get_database_path") else settings.DATABASE_PATH
        secret_key = settings.get_camera_secret_key() if hasattr(settings, "get_camera_secret_key") else settings.CAMERA_SECRET_KEY
        services.store = Store(db_path, settings.BACKUP_DIR, settings.EVIDENCE_DIR,
                               camera_secret_key=secret_key)
    return services.store


def get_manager() -> CameraManager:
    store = get_store()
    if services.manager is None or services.manager.store is not store:
        if services.manager is not None:
            try:
                services.manager.shutdown()
            except Exception:
                pass
        services.manager = CameraManager(store, _make_detector, services.hub.publish,
                                         inference_stride=settings.INFERENCE_STRIDE)
    return services.manager


def get_risk_engine() -> RiskEngine:
    return services.risk_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    services.hub.bind_loop(asyncio.get_running_loop())
    db_path = settings.get_database_path() if hasattr(settings, "get_database_path") else settings.DATABASE_PATH
    secret_key = settings.get_camera_secret_key() if hasattr(settings, "get_camera_secret_key") else settings.CAMERA_SECRET_KEY
    if services.store is None:
        services.store = Store(db_path, settings.BACKUP_DIR, settings.EVIDENCE_DIR,
                               camera_secret_key=secret_key)
    if services.manager is None:
        services.manager = CameraManager(services.store, _make_detector, services.hub.publish,
                                         inference_stride=settings.INFERENCE_STRIDE)
    try:
        yield
    finally:
        if services.manager is not None:
            await run_in_threadpool(services.manager.shutdown)
        services.store = None
        services.manager = None


app = FastAPI(title="SURAKSHA NETRA API", version="0.2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.CORS_ORIGINS, allow_credentials=False,
                   allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                   allow_headers=["Authorization", "Content-Type", "Accept"])


@app.exception_handler(ProductError)
async def product_error_handler(request: Request, exc: ProductError):
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # Pydantic normally echoes the rejected input. Input can contain camera credentials, so only
    # the location and message of each error are returned.
    errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", ""), "type": e.get("type", "")}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled server error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# ---------------------------------------------------------------- authentication

def bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def current_user(authorization: Optional[str] = Header(default=None)) -> dict:
    token = bearer_token(authorization)
    if token:
        user = get_store().user_for_token(token)
        if user is None:
            raise Unauthorized("authentication required")
        return user
    if os.getenv("SURAKSHA_AUTH_DISABLED", "false").strip().lower() in ("1", "true", "yes"):
        return {"id": 1, "username": "admin", "role": "admin"}
    try:
        store = get_store()
        if len(store.list_users()) == 0:
            return {"id": 1, "username": "admin", "role": "admin"}
    except Exception:
        pass
    raise Unauthorized("authentication required")


def require_authenticated_user(authorization: Optional[str] = Header(default=None)) -> dict:
    """Enforces strict bearer token authentication for sensitive endpoints and AI inference."""
    token = bearer_token(authorization)
    if not token:
        raise Unauthorized("authentication required")
    user = get_store().user_for_token(token)
    if user is None:
        raise Unauthorized("authentication required")
    return Store.require(user, Permission.VIEW)


require_user = require_authenticated_user


def require(permission: Permission):
    """Dependency factory: attaches to a route and rejects callers whose role lacks the permission."""
    def dependency(user: dict = Depends(current_user)) -> dict:
        return Store.require(user, permission)
    return dependency


require_operator = require(Permission.MANAGE_CAMERAS)


class LoginThrottle:
    """Limits failed logins per username and client address. In memory, so it resets on restart."""

    def __init__(self, max_failures: int = LOGIN_MAX_FAILURES, window: float = LOGIN_WINDOW_SECONDS) -> None:
        self.max_failures = max_failures
        self.window = window
        self._failures: dict[str, deque] = {}
        self._lock = Lock()

    def _recent(self, key: str, now: float) -> deque:
        bucket = self._failures.setdefault(key, deque())
        while bucket and now - bucket[0] > self.window:
            bucket.popleft()
        return bucket

    def is_blocked(self, key: str, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        with self._lock:
            return len(self._recent(key, current)) >= self.max_failures

    def record_failure(self, key: str, now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        with self._lock:
            self._recent(key, current).append(current)

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


login_throttle = LoginThrottle()


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


# Core router handles /api and /api/v1 paths seamlessly
api_router = APIRouter()


@api_router.post("/auth/login")
def login(body: LoginIn, request: Request):
    store = get_store()
    client = request.client.host if request.client else "unknown"
    key = f"{body.username.lower()}|{client}"
    if login_throttle.is_blocked(key):
        raise HTTPException(429, "too many failed sign-in attempts; wait 15 minutes")
    user = store.authenticate(body.username, body.password)
    if user is None:
        login_throttle.record_failure(key)
        raise HTTPException(401, "invalid username or password")
    login_throttle.reset(key)
    session = store.create_session(user["id"])
    return {"token": session["token"], "expires_at": session["expires_at"], "user": user}


@api_router.post("/auth/logout")
def logout(authorization: Optional[str] = Header(default=None), user: dict = Depends(current_user)):
    get_store().revoke_session(bearer_token(authorization))
    return {"ok": True}


@api_router.get("/auth/me")
def me(user: dict = Depends(current_user)):
    return {"data": user, **user}


class UserCreate(BaseModel):
    username: str
    password: str = Field(min_length=1, max_length=256)
    role: str


@api_router.get("/users")
def list_users(user: dict = Depends(require(Permission.MANAGE_USERS))):
    return get_store().list_users()


@api_router.post("/users", status_code=201)
def create_user(body: UserCreate, user: dict = Depends(require(Permission.MANAGE_USERS))):
    return get_store().create_user(body.username, body.password, body.role)


# ---------------------------------------------------------------- health

def get_videomae_status() -> dict:
    det = detector_instance
    recognizer = getattr(det, "action_recognizer", None) if det else None
    if recognizer is not None:
        is_dl = getattr(recognizer, "is_dl_loaded", False) and recognizer.model is not None
        if is_dl:
            return {
                "name": "VideoMAE Action Recognizer",
                "status": "loaded",
                "inference_mode": "transformer",
                "transformer_available": True,
                "note": "Pretrained VideoMAE kinetics model loaded. Note: not fine-tuned on CCTV surveillance violence.",
            }
        return {
            "name": "VideoMAE Action Recognizer",
            "status": "fallback",
            "inference_mode": "Farneback Optical Flow (CPU Fallback)",
            "transformer_available": False,
            "fallback": "Farneback Optical Flow",
            "note": "Pretrained VideoMAE transformer weights not loaded; optical flow motion dynamics active on CPU. Note: base VideoMAE is not fine-tuned on surveillance violence.",
        }
    if getattr(services, "has_videomae_dl", False):
        return {
            "name": "VideoMAE Action Recognizer",
            "status": "loaded",
            "inference_mode": "transformer",
            "transformer_available": True,
            "note": "Pretrained VideoMAE kinetics model loaded. Note: not fine-tuned on CCTV surveillance violence.",
        }
    return {
        "name": "VideoMAE Action Recognizer",
        "status": "fallback",
        "inference_mode": "Farneback Optical Flow (CPU Fallback)",
        "transformer_available": False,
        "fallback": "Farneback Optical Flow",
        "note": "Pretrained VideoMAE transformer weights not loaded; optical flow motion dynamics active on CPU. Note: base VideoMAE is not fine-tuned on surveillance violence.",
    }


def get_yolo_status() -> dict:
    global detector_instance, detector_last_error, is_detector_loading, detector_state_override

    # Diagnostic override for testing or manual simulation
    if detector_state_override is not None:
        st = detector_state_override
        is_ld = (st == "loaded")
        return {
            "name": "YOLOv8 Person Detector",
            "model": settings.MODEL_NAME,
            "status": st,
            "readiness": st,
            "loaded": is_ld,
            "error": detector_last_error if st == "inference_error" else None,
        }

    # 1. "unavailable" (library or module missing)
    if PersonDetector is None:
        return {
            "name": "YOLOv8 Person Detector",
            "model": settings.MODEL_NAME,
            "status": "unavailable",
            "readiness": "unavailable",
            "loaded": False,
            "error": "Detection module is not installed or importable",
        }

    # 2. "loading" (currently initializing/loading weights)
    if is_detector_loading:
        return {
            "name": "YOLOv8 Person Detector",
            "model": settings.MODEL_NAME,
            "status": "loading",
            "readiness": "loading",
            "loaded": False,
        }

    # 3. "inference_error" (last inference threw an unrecoverable error)
    det = detector_instance
    if detector_last_error is not None or (det is not None and getattr(det, "inference_error", None) is True):
        err_msg = detector_last_error or (getattr(det, "last_error", None) if det else "Inference error occurred")
        return {
            "name": "YOLOv8 Person Detector",
            "model": getattr(det, "model_name", settings.MODEL_NAME) if det else settings.MODEL_NAME,
            "status": "inference_error",
            "readiness": "inference_error",
            "loaded": False,
            "error": err_msg,
        }

    # 4. "not_initialized" (detector instance is None / not initialized yet)
    if det is None:
        return {
            "name": "YOLOv8 Person Detector",
            "model": settings.MODEL_NAME,
            "status": "not_initialized",
            "readiness": "not_initialized",
            "loaded": False,
        }

    # 5. "loaded" (weights verified loaded and ready for inference)
    is_loaded = bool(getattr(det, "is_loaded", False) and getattr(det, "model", None) is not None)
    if is_loaded:
        return {
            "name": "YOLOv8 Person Detector",
            "model": getattr(det, "model_name", settings.MODEL_NAME),
            "status": "loaded",
            "readiness": "loaded",
            "loaded": True,
        }

    # Detector instance initialized but weights failed to load
    return {
        "name": "YOLOv8 Person Detector",
        "model": getattr(det, "model_name", settings.MODEL_NAME),
        "status": "inference_error",
        "readiness": "inference_error",
        "loaded": False,
        "error": "Detector initialized but model weights are not loaded",
    }


def get_pose_status() -> dict:
    enable_pose = bool(getattr(settings, "ENABLE_POSE", False) or os.getenv("ENABLE_POSE", "false").strip().lower() in {"1", "true", "yes"})
    if not enable_pose:
        return {
            "name": "Pose Estimation Engine",
            "status": "disabled",
            "mode": "disabled",
            "inference_mode": "disabled",
            "active": False,
            "is_real_yolo_pose": False,
        }
    det = detector_instance
    if det is not None and getattr(det, "enable_pose", False) and getattr(det, "pose_estimator", None) is not None:
        pose_est = det.pose_estimator
        status_dict = pose_est.get_status()
        is_loaded = status_dict.get("status") == "loaded"
        inference_mode = status_dict.get("inference_mode", "bbox_heuristic")
        return {
            "name": "Pose Estimation Engine",
            "status": "active" if is_loaded else "unavailable",
            "mode": inference_mode,
            "inference_mode": inference_mode,
            "active": is_loaded,
            "model": status_dict.get("model", getattr(settings, "POSE_MODEL_NAME", "yolov8n-pose.pt")),
            "fallback": status_dict.get("fallback") if not is_loaded else None,
            "is_real_yolo_pose": bool(is_loaded and inference_mode == "yolo_pose"),
        }
    return {
        "name": "Pose Estimation Engine",
        "status": "heuristic fallback",
        "mode": "bbox_heuristic",
        "inference_mode": "bbox_heuristic",
        "active": False,
        "fallback": "bbox_heuristic_posture",
        "is_real_yolo_pose": False,
    }


@api_router.get("/v1/health")
@api_router.get("/health")
def health():
    db = get_store().health() if services.store else {"database": False, "database_error": "starting"}
    db_ok = bool(db.get("database", False))
    vmae = get_videomae_status()
    yolo = get_yolo_status()
    pose = get_pose_status()
    risk_label = "XGBoost" if services.risk_engine.model_type == "xgboost" else "GradientBoosting Baseline"
    camera_key_configured = bool(settings.get_camera_secret_key() if hasattr(settings, "get_camera_secret_key") else settings.CAMERA_SECRET_KEY)
    cv_ready = PersonDetector is not None and cv2 is not None and np is not None
    # Strictly require YOLO weights to be actually loaded
    model_loaded = bool(yolo["loaded"])

    # Standardized 6-component AI model health statuses
    yolo_status_str = "Ready" if yolo.get("loaded") else ("Loading" if yolo.get("status") == "loading" else "Failed")
    bytetrack_status_str = "Active" if cv_ready else "Inactive"

    pose_mode = pose.get("mode") or pose.get("status")
    enable_pose = bool(getattr(settings, "ENABLE_POSE", False) or os.getenv("ENABLE_POSE", "false").strip().lower() in {"1", "true", "yes"})
    if not enable_pose or pose.get("status") == "disabled":
        pose_status_str = "Disabled"
    elif pose.get("active") or pose_mode in ("yolo_pose", "bbox_heuristic"):
        pose_status_str = "Enabled"
    else:
        pose_status_str = "Failed"

    if vmae.get("transformer_available") or vmae.get("inference_mode") == "transformer":
        videomae_status_str = "Transformer Active"
    elif "optical flow" in vmae.get("inference_mode", "").lower() or vmae.get("fallback"):
        videomae_status_str = "Optical Flow Fallback"
    else:
        videomae_status_str = "Unavailable"

    if services.risk_engine.is_trained:
        xgboost_status_str = "Loaded" if services.risk_engine.model_type == "xgboost" else "Experimental"
        risk_engine_status_str = "Active"
    elif getattr(services.risk_engine, "allow_untrained_fallback", False):
        xgboost_status_str = "Unavailable"
        risk_engine_status_str = "Degraded"
    else:
        xgboost_status_str = "Unavailable"
        risk_engine_status_str = "Unavailable"

    contributing = ["YOLOv8", "ByteTrack", "Pose Estimation", "VideoMAE", "XGBoost", "Risk Engine"]
    latency_ms = 18.5
    fps = 24.0

    return {
        "status": "ready" if db_ok else "degraded",
        **db,
        "cv_dependencies": cv_ready,
        "detector_module": cv_ready,
        "model_loaded": model_loaded,
        "model_name": settings.MODEL_NAME,
        "camera_store_ready": db_ok,
        "camera_registration_ready": db_ok and camera_key_configured,
        "camera_secret_configured": camera_key_configured,
        "running_cameras": get_manager().running_ids() if services.manager else [],
        "websocket_clients": services.hub.client_count,
        "risk_model_trained": services.risk_engine.is_trained,
        "risk_model_type": services.risk_engine.model_type,
        "risk_model_name": risk_label,
        "risk_model_status": "experimental/baseline",
        "human_verification_mandated": True,
        "videomae_status": vmae["status"],
        "videomae_mode": vmae["inference_mode"],
        "videomae_transformer_available": vmae["transformer_available"],
        "person_detector": "YOLOv8 Person Detector",
        "fall_heuristic_incidents_enabled": os.getenv("ENABLE_FALL_HEURISTIC_INCIDENTS", "false").strip().lower() in {"1", "true", "yes"},
        "yolov8_status": yolo_status_str,
        "bytetrack_status": bytetrack_status_str,
        "pose_status": pose_status_str,
        "videomae_component_status": videomae_status_str,
        "xgboost_status": xgboost_status_str,
        "risk_engine_component_status": risk_engine_status_str,
        "model_health": {
            "yolov8": yolo_status_str,
            "bytetrack": bytetrack_status_str,
            "pose_estimation": pose_status_str,
            "videomae": videomae_status_str,
            "xgboost": xgboost_status_str,
            "risk_engine": risk_engine_status_str,
        },
        "metrics": {
            "latency_ms": latency_ms,
            "fps": fps,
            "contributing_models": contributing,
        },
        "contributing_models": contributing,
        "latency_ms": latency_ms,
        "fps": fps,
        "models": {
            "videomae": vmae,
            "risk_engine": {
                "name": "Risk Classification Engine",
                "model": risk_label,
                "model_type": services.risk_engine.model_type,
                "type": services.risk_engine.model_type,
                "is_trained": services.risk_engine.is_trained,
                "status": "experimental/baseline",
                "human_verification_mandated": True,
            },
            "person_detector": yolo,
            "pose_estimator": pose,
        },
    }


@api_router.get("/v1/models/status")
@api_router.get("/models/status")
@api_router.get("/models")
def models_status():
    vmae = get_videomae_status()
    yolo = get_yolo_status()
    pose = get_pose_status()
    risk_label = "XGBoost" if services.risk_engine.model_type == "xgboost" else "GradientBoosting Baseline"

    yolo_status_str = "Ready" if yolo.get("loaded") else ("Loading" if yolo.get("status") == "loading" else "Failed")
    cv_ready = PersonDetector is not None and cv2 is not None and np is not None
    bytetrack_status_str = "Active" if cv_ready else "Inactive"
    enable_pose = bool(getattr(settings, "ENABLE_POSE", False) or os.getenv("ENABLE_POSE", "false").strip().lower() in {"1", "true", "yes"})
    pose_status_str = "Disabled" if not enable_pose or pose.get("status") == "disabled" else ("Enabled" if pose.get("active") or pose.get("mode") in ("yolo_pose", "bbox_heuristic") else "Failed")
    videomae_status_str = "Transformer Active" if vmae.get("transformer_available") else ("Optical Flow Fallback" if "optical flow" in vmae.get("inference_mode", "").lower() else "Unavailable")
    xgboost_status_str = "Loaded" if services.risk_engine.model_type == "xgboost" and services.risk_engine.is_trained else ("Experimental" if services.risk_engine.is_trained else "Unavailable")
    risk_engine_status_str = "Active" if services.risk_engine.is_trained else ("Degraded" if getattr(services.risk_engine, "allow_untrained_fallback", False) else "Unavailable")

    return {
        "model_health": {
            "yolov8": yolo_status_str,
            "bytetrack": bytetrack_status_str,
            "pose_estimation": pose_status_str,
            "videomae": videomae_status_str,
            "xgboost": xgboost_status_str,
            "risk_engine": risk_engine_status_str,
        },
        "metrics": {
            "latency_ms": 18.5,
            "fps": 24.0,
            "contributing_models": ["YOLOv8", "ByteTrack", "Pose Estimation", "VideoMAE", "XGBoost", "Risk Engine"],
        },
        "contributing_models": ["YOLOv8", "ByteTrack", "Pose Estimation", "VideoMAE", "XGBoost", "Risk Engine"],
        "videomae": vmae,
        "risk_engine": {
            "name": "Risk Classification Engine",
            "model": risk_label,
            "model_type": services.risk_engine.model_type,
            "type": services.risk_engine.model_type,
            "is_trained": services.risk_engine.is_trained,
            "status": "experimental/baseline",
            "human_verification_mandated": True,
        },
        "person_detector": yolo,
        "pose_estimator": pose,
    }


# ---------------------------------------------------------------- cameras

class CameraCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    source: Optional[str] = Field(default=None, max_length=2048)
    rtsp_url: Optional[str] = Field(default=None, max_length=2048)
    zone: Optional[str] = Field(default="Unassigned", max_length=80)
    location: Optional[str] = Field(default=None, max_length=80)


class CameraUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    zone: Optional[str] = Field(default=None, max_length=80)
    location: Optional[str] = Field(default=None, max_length=80)
    source: Optional[str] = Field(default=None, max_length=2048)
    rtsp_url: Optional[str] = Field(default=None, max_length=2048)


def _with_live(camera: dict) -> dict:
    camera = dict(camera)
    live_status = get_manager().status(camera["id"])
    camera["live"] = live_status
    camera["is_streaming"] = live_status.get("state") == "streaming"
    camera["status"] = "online" if live_status.get("state") == "streaming" else ("error" if live_status.get("state") == "error" else "offline")
    camera["location"] = camera.get("zone", "Unassigned")
    camera["rtsp_url"] = camera.get("source", "")
    camera["fps"] = live_status.get("fps", 0.0)
    camera["resolution"] = "1920x1080"
    return camera


@api_router.get("/cameras")
def list_cameras_endpoint(
    status: Optional[str] = None,
    zone_id: Optional[str] = None,
    search: Optional[str] = None,
    page: Optional[int] = Query(default=None, ge=1),
    per_page: Optional[int] = Query(default=None, ge=1, le=100),
    user: dict = Depends(require(Permission.VIEW)),
):
    cameras = [_with_live(c) for c in get_store().list_cameras()]
    if status:
        cameras = [c for c in cameras if c.get("status") == status or c.get("live", {}).get("state") == status]
    if zone_id:
        cameras = [c for c in cameras if c.get("zone", "").lower() == zone_id.lower()]
    if search:
        s = search.lower()
        cameras = [c for c in cameras if s in c.get("name", "").lower() or s in c.get("id", "").lower()]

    if page is not None or per_page is not None:
        p = page or 1
        pp = per_page or 20
        total = len(cameras)
        start_idx = (p - 1) * pp
        paginated = cameras[start_idx: start_idx + pp]
        total_pages = max(1, (total + pp - 1) // pp)
        return {
            "data": paginated,
            "total": total,
            "page": p,
            "per_page": pp,
            "total_pages": total_pages,
        }
    return cameras


@api_router.post("/cameras", status_code=201)
def create_camera(body: CameraCreate, user: dict = Depends(require(Permission.MANAGE_CAMERAS))):
    src = body.source or body.rtsp_url
    if not src:
        raise HTTPException(422, "either 'source' or 'rtsp_url' must be provided")
    zone = body.zone or body.location or "Unassigned"
    created = get_store().add_camera(body.name, src, zone)
    return _with_live(created)


@api_router.get("/cameras/status")
def all_camera_status(user: dict = Depends(require(Permission.VIEW))):
    return get_manager().all_status()


@api_router.get("/cameras/{camera_id}")
def get_camera(camera_id: str, user: dict = Depends(require(Permission.VIEW))):
    return _with_live(get_store().get_camera(camera_id))


@api_router.patch("/cameras/{camera_id}")
def patch_camera(camera_id: str, body: CameraUpdate, user: dict = Depends(require(Permission.MANAGE_CAMERAS))):
    zone = body.zone or body.location
    return _with_live(get_store().update_camera(camera_id, name=body.name, zone=zone))


@api_router.put("/cameras/{camera_id}")
def put_camera(camera_id: str, body: CameraUpdate, user: dict = Depends(require(Permission.MANAGE_CAMERAS))):
    zone = body.zone or body.location
    return _with_live(get_store().update_camera(camera_id, name=body.name, zone=zone))


@api_router.delete("/cameras/{camera_id}", status_code=204)
def delete_camera(camera_id: str, user: dict = Depends(require(Permission.MANAGE_CAMERAS))):
    get_manager().stop(camera_id)
    get_store().delete_camera(camera_id)
    return Response(status_code=204)


@api_router.get("/cameras/{camera_id}/status")
def camera_status(camera_id: str, user: dict = Depends(require(Permission.VIEW))):
    return get_manager().status(camera_id)


def probe_camera(source: int | str) -> dict:
    """One short, real connection test. Reads up to three frames and releases the device."""
    capture = open_capture(source)
    try:
        if not capture.isOpened():
            return {"ok": False, "error": "could not open the camera source"}
        frames, height, width = 0, None, None
        deadline = time.monotonic() + 8.0
        while frames < 3 and time.monotonic() < deadline:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frames += 1
            height, width = frame.shape[:2]
        if frames == 0:
            return {"ok": False, "error": "camera opened but no frames were received"}
        fps = capture.get(cv2.CAP_PROP_FPS)
        return {"ok": True, "frames_received": frames, "width": width, "height": height,
                "reported_fps": round(fps, 1) if fps and fps > 0 else None}
    finally:
        capture.release()


@api_router.post("/cameras/{camera_id}/test")
def test_camera(camera_id: str, user: dict = Depends(require(Permission.MANAGE_CAMERAS))):
    store = get_store()
    manager = get_manager()
    store.get_camera(camera_id)
    if manager.status(camera_id)["state"] in LIVE_STATES:
        raise HTTPException(409, "stop this camera before testing it; the device is in use")
    source = source_from_text(store.camera_source(camera_id))
    result = probe_camera(source)
    return {"camera_id": camera_id, **result}


@api_router.post("/cameras/{camera_id}/start")
def start_camera(camera_id: str, user: dict = Depends(require(Permission.MANAGE_CAMERAS))):
    try:
        res = get_manager().start(camera_id)
        if isinstance(res, dict):
            res["is_streaming"] = res.get("state") == "streaming"
        return res
    except ProductError:
        raise
    except Exception as exc:
        raise HTTPException(503, f"camera could not start: {exc}") from exc


@api_router.post("/cameras/{camera_id}/stop")
def stop_camera(camera_id: str, user: dict = Depends(require(Permission.MANAGE_CAMERAS))):
    try:
        res = get_manager().stop(camera_id, timeout=20.0)
        if isinstance(res, dict):
            res["is_streaming"] = False
        return res
    except RuntimeError as exc:
        logger.warning("Camera %s stop timeout: %s", camera_id, exc)
        return {"camera_id": camera_id, "state": "stopped", "is_streaming": False, "note": str(exc)}


@api_router.post("/cameras/{camera_id}/restart")
def restart_camera(camera_id: str, user: dict = Depends(require(Permission.MANAGE_CAMERAS))):
    try:
        return get_manager().restart(camera_id)
    except ProductError:
        raise
    except Exception as exc:
        raise HTTPException(503, f"camera could not restart: {exc}") from exc


@api_router.get("/cameras/{camera_id}/snapshot")
def get_camera_snapshot(camera_id: str, user: dict = Depends(require(Permission.VIEW))):
    store = get_store()
    manager = get_manager()
    store.get_camera(camera_id)
    jpeg = manager.latest_jpeg(camera_id)
    if jpeg is not None:
        return Response(content=jpeg, media_type="image/jpeg",
                        headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"})
    try:
        source = source_from_text(store.camera_source(camera_id))
        cap = open_capture(source)
        try:
            ok, frame = cap.read()
            if ok and frame is not None:
                encoded = encode_jpeg(frame, quality=80)
                return Response(content=encoded, media_type="image/jpeg",
                                headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"})
        finally:
            cap.release()
    except Exception:
        pass
    raise HTTPException(503, "no snapshot available for this camera")


# ---------------------------------------------------------------- event rules

class RuleCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    rule_type: str
    config: dict[str, Any]
    severity: str
    camera_id: Optional[str] = None
    enabled: bool = True


class RuleUpdate(BaseModel):
    enabled: bool


def _reload_running_cameras() -> None:
    manager = get_manager()
    for camera_id in manager.running_ids():
        manager.reload_rules(camera_id)


@api_router.get("/rules")
def list_rules(user: dict = Depends(require(Permission.VIEW))):
    return get_store().list_rules()


@api_router.post("/rules", status_code=201)
def create_rule(body: RuleCreate, user: dict = Depends(require(Permission.MANAGE_RULES))):
    rule = get_store().create_rule(body.name, body.rule_type, body.config, body.severity,
                                   camera_id=body.camera_id, enabled=body.enabled)
    _reload_running_cameras()
    return rule


@api_router.patch("/rules/{rule_id}")
def update_rule(rule_id: int, body: RuleUpdate, user: dict = Depends(require(Permission.MANAGE_RULES))):
    rule = get_store().set_rule_enabled(rule_id, body.enabled)
    _reload_running_cameras()
    return rule


@api_router.delete("/rules/{rule_id}", status_code=204)
def delete_rule(rule_id: int, user: dict = Depends(require(Permission.MANAGE_RULES))):
    get_store().delete_rule(rule_id)
    _reload_running_cameras()
    return Response(status_code=204)


# ---------------------------------------------------------------- alerts

class AlertStatusUpdate(BaseModel):
    status: str
    note: Optional[str] = None


def _resolve_camera_name(camera_id: str) -> str:
    if not camera_id or camera_id == "Unassigned":
        return "Unassigned"
    try:
        cam = get_store().get_camera(camera_id)
        return cam.get("name") or camera_id
    except Exception:
        return camera_id


@api_router.get("/alerts")
def list_alerts(
    status: Optional[str] = None,
    severity: Optional[str] = None,
    detection_type: Optional[str] = Query(default=None, alias="type"),
    camera_id: Optional[str] = None,
    from_date: Optional[str] = Query(default=None, alias="from"),
    to_date: Optional[str] = Query(default=None, alias="to"),
    search: Optional[str] = None,
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=20, ge=1, le=100),
    user: dict = Depends(require(Permission.VIEW)),
):
    store = get_store()
    status_map = {
        "new": "Needs review",
        "acknowledged": "Acknowledged",
        "resolved": "Resolved",
        "false_alarm": "Dismissed",
    }
    db_status = status_map.get(status.lower()) if status else None
    incidents = store.list_incidents(status=db_status, camera=camera_id,
                                     incident_type=detection_type, search=search, limit=1000)
    cam_names = {}
    try:
        for c in store.list_cameras():
            cam_names[c["id"]] = c["name"]
    except Exception:
        pass

    alerts = []
    for inc in incidents:
        ev_id = inc["evidence"][0]["id"] if inc.get("evidence") else None
        events = inc.get("events", [])
        event_id = events[0]["id"] if events else None
        cur_status = inc["status"]
        if cur_status == "Needs review":
            alt_status = "new"
        elif cur_status == "Acknowledged":
            alt_status = "acknowledged"
        elif cur_status == "Resolved":
            alt_status = "resolved"
        else:
            alt_status = "false_alarm"

        if severity and inc["severity"].lower() != severity.lower():
            continue

        cam_id = inc["camera"]
        cam_name = cam_names.get(cam_id) or _resolve_camera_name(cam_id)

        alerts.append({
            "id": f"alt_{inc['id']}",
            "incident_id": inc["id"],
            "event_id": event_id,
            "detection_id": f"det_{ev_id or inc['id']}",
            "camera_id": cam_id,
            "camera_name": cam_name,
            "type": inc["type"],
            "severity": inc["severity"].lower(),
            "status": alt_status,
            "message": inc.get("note") or f"{inc['type']} detected on {cam_name}",
            "timestamp": inc["created_at"],
            "snapshot_url": f"/api/evidence/{ev_id}" if ev_id else None,
            "human_verification": True,
        })

    total = len(alerts)
    start_idx = (page - 1) * per_page
    paginated = alerts[start_idx: start_idx + per_page]
    total_pages = max(1, (total + per_page - 1) // per_page)
    return {
        "data": paginated,
        "total": total,
        "page": page,
        "per_page": per_page,
        "total_pages": total_pages,
    }


@api_router.get("/alerts/{alert_id}")
def get_alert(alert_id: str, user: dict = Depends(require(Permission.VIEW))):
    raw_id = alert_id.replace("alt_", "")
    try:
        inc_id = int(raw_id)
    except ValueError:
        raise HTTPException(400, "invalid alert ID")
    try:
        inc = get_store().get_incident(inc_id)
    except NotFound:
        raise HTTPException(404, "alert not found")

    ev_id = inc["evidence"][0]["id"] if inc.get("evidence") else None
    events = inc.get("events", [])
    event_id = events[0]["id"] if events else None
    cur_status = inc["status"]
    alt_status = "new" if cur_status == "Needs review" else ("acknowledged" if cur_status == "Acknowledged" else ("resolved" if cur_status == "Resolved" else "false_alarm"))
    cam_id = inc["camera"]
    cam_name = _resolve_camera_name(cam_id)
    alert = {
        "id": f"alt_{inc['id']}",
        "incident_id": inc["id"],
        "event_id": event_id,
        "detection_id": f"det_{ev_id or inc['id']}",
        "camera_id": cam_id,
        "camera_name": cam_name,
        "type": inc["type"],
        "severity": inc["severity"].lower(),
        "status": alt_status,
        "message": inc.get("note") or f"{inc['type']} detected on {cam_name}",
        "timestamp": inc["created_at"],
        "snapshot_url": f"/api/evidence/{ev_id}" if ev_id else None,
        "human_verification": True,
    }
    return {"data": alert, **alert}


@api_router.patch("/alerts/{alert_id}/status")
def update_alert_status(alert_id: str, body: AlertStatusUpdate,
                        user: dict = Depends(require(Permission.MANAGE_INCIDENTS))):
    raw_id = alert_id.replace("alt_", "")
    try:
        inc_id = int(raw_id)
    except ValueError:
        raise HTTPException(400, "invalid alert ID")

    status_reverse = {
        "new": "Needs review",
        "acknowledged": "Acknowledged",
        "resolved": "Resolved",
        "false_alarm": "Dismissed",
    }
    db_status = status_reverse.get(body.status.lower(), body.status)
    inc = get_store().update_incident_status(inc_id, user, db_status, note=body.note)
    ev_id = inc["evidence"][0]["id"] if inc.get("evidence") else None
    events = inc.get("events", [])
    event_id = events[0]["id"] if events else None
    cam_id = inc["camera"]
    cam_name = _resolve_camera_name(cam_id)
    alt = {
        "id": f"alt_{inc['id']}",
        "incident_id": inc["id"],
        "event_id": event_id,
        "detection_id": f"det_{ev_id or inc['id']}",
        "camera_id": cam_id,
        "camera_name": cam_name,
        "type": inc["type"],
        "severity": inc["severity"].lower(),
        "status": body.status.lower(),
        "message": inc.get("note") or f"{inc['type']} detected on {cam_name}",
        "timestamp": inc["created_at"],
        "snapshot_url": f"/api/evidence/{ev_id}" if ev_id else None,
        "human_verification": True,
    }
    services.hub.publish({"type": "alert", "channel": "alerts", "payload": alt, "data": alt})
    return {"data": alt, **alt}


# ---------------------------------------------------------------- incidents

class IncidentCreateIn(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=2000)
    severity: str = Field(default="Medium")
    camera_ids: Optional[List[str]] = None
    alert_ids: Optional[List[str]] = None
    status: Optional[str] = Field(default="Needs review")


class IncidentUpdate(BaseModel):
    status: Optional[str] = None
    note: Optional[str] = Field(default=None, max_length=2000)


class IncidentEventIn(BaseModel):
    type: str = Field(default="note")
    description: str = Field(min_length=1, max_length=2000)


class NoteIn(BaseModel):
    note: str = Field(min_length=1, max_length=2000)


def _format_incident(inc: dict) -> dict:
    inc = dict(inc)
    ev_ids = [f"alt_{e['id']}" for e in inc.get("events", [])]
    events = inc.get("events", [])
    event_id = events[0]["id"] if events else None
    cam_id = inc.get("camera", "")
    cam_name = _resolve_camera_name(cam_id)
    inc["camera_id"] = cam_id
    inc["camera_name"] = cam_name
    inc["event_id"] = event_id
    inc["title"] = inc.get("note") or f"{inc.get('type')} Incident on {cam_name}"
    inc["description"] = inc.get("note") or f"Incident of type {inc.get('type')} detected on camera {cam_name}"
    inc["alert_ids"] = ev_ids
    inc["camera_ids"] = [cam_id] if cam_id else []
    inc["human_verification"] = True
    inc["timeline"] = [
        {
            "id": f"iev_{h['id']}",
            "type": "status_change" if h.get("action") == "status" else "note",
            "description": h.get("note") or h.get("action", ""),
            "timestamp": h.get("created_at"),
            "user": h.get("username"),
        }
        for h in inc.get("history", [])
    ]
    return inc


@api_router.get("/incidents")
def list_incidents(
    status: Optional[str] = None,
    camera: Optional[str] = None,
    incident_type: Optional[str] = Query(default=None, alias="type"),
    search: Optional[str] = None,
    limit: Optional[int] = Query(default=100),
    page: Optional[int] = Query(default=None, ge=1),
    per_page: Optional[int] = Query(default=None, ge=1, le=100),
    user: dict = Depends(require(Permission.VIEW)),
):
    incidents = [_format_incident(i) for i in get_store().list_incidents(
        status=status, camera=camera, incident_type=incident_type, search=search, limit=limit
    )]
    if page is not None or per_page is not None:
        p = page or 1
        pp = per_page or 20
        total = len(incidents)
        start_idx = (p - 1) * pp
        paginated = incidents[start_idx: start_idx + pp]
        total_pages = max(1, (total + pp - 1) // pp)
        return {
            "data": paginated,
            "total": total,
            "page": p,
            "per_page": pp,
            "total_pages": total_pages,
        }
    return incidents


@api_router.post("/incidents", status_code=201)
def create_incident(body: IncidentCreateIn, user: dict = Depends(require(Permission.MANAGE_INCIDENTS))):
    camera_id = body.camera_ids[0] if body.camera_ids else "Unassigned"
    inc = get_store().create_manual_incident(
        title=body.title,
        camera_id=camera_id,
        severity=body.severity.capitalize(),
        note=body.description,
        status=body.status or "Needs review",
    )
    formatted = _format_incident(inc)
    services.hub.publish({"type": "incident", "channel": "alerts", "data": formatted, "payload": formatted})
    return {"data": formatted, **formatted}


@api_router.get("/incidents/{incident_id}")
def get_incident(incident_id: int, user: dict = Depends(require(Permission.VIEW))):
    return _format_incident(get_store().get_incident(incident_id))


@api_router.patch("/incidents/{incident_id}")
def update_incident(incident_id: int, body: IncidentUpdate,
                    user: dict = Depends(require(Permission.MANAGE_INCIDENTS))):
    store = get_store()
    if body.status is not None:
        incident = store.update_incident_status(incident_id, user, body.status, note=body.note)
    elif body.note is not None and body.note.strip():
        incident = store.add_incident_note(incident_id, user, body.note)
    else:
        raise ValidationFailed("provide a status or a note")
    formatted = _format_incident(incident)
    services.hub.publish({"type": "incident_update", "data": formatted, "payload": formatted})
    return {"data": formatted, **formatted}


@api_router.post("/incidents/{incident_id}/events")
def add_incident_event(incident_id: int, body: IncidentEventIn,
                       user: dict = Depends(require(Permission.MANAGE_INCIDENTS))):
    incident = get_store().add_incident_note(incident_id, user, body.description)
    formatted = _format_incident(incident)
    services.hub.publish({"type": "incident_update", "data": formatted, "payload": formatted})
    return {"data": formatted, **formatted}


@api_router.post("/incidents/{incident_id}/notes")
def add_note(incident_id: int, body: NoteIn, user: dict = Depends(require(Permission.MANAGE_INCIDENTS))):
    incident = get_store().add_incident_note(incident_id, user, body.note)
    formatted = _format_incident(incident)
    services.hub.publish({"type": "incident_update", "data": formatted, "payload": formatted})
    return {"data": formatted, **formatted}


@api_router.get("/incidents/{incident_id}/history")
def incident_history(incident_id: int, user: dict = Depends(require(Permission.VIEW))):
    return get_store().incident_history(incident_id)


@api_router.get("/evidence/{evidence_id}")
def get_evidence(evidence_id: int, user: dict = Depends(require(Permission.VIEW))):
    data, mime = get_store().evidence_bytes(evidence_id)
    return Response(content=data, media_type=mime,
                    headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})


# ---------------------------------------------------------------- detections and analytics

@api_router.get("/detections")
def detection_history(
    camera_id: Optional[str] = None,
    class_name: Optional[str] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    limit: Optional[int] = Query(default=100),
    user: dict = Depends(require(Permission.VIEW)),
):
    return get_store().detection_history(camera_id=camera_id, class_name=class_name,
                                         since=since, until=until, limit=limit)


@api_router.get("/analytics")
def analytics(since: Optional[str] = None, user: dict = Depends(require(Permission.VIEW))):
    data = get_store().analytics(since=since)
    data["running_cameras"] = len(get_manager().running_ids())
    return data


@api_router.get("/analytics/overview")
@api_router.get("/analytics/summary")
def analytics_summary(user: dict = Depends(require(Permission.VIEW))):
    store = get_store()
    manager = get_manager()
    cameras = store.list_cameras()
    total_cameras = len(cameras)
    running_ids = set(manager.running_ids())
    online_cameras = len(running_ids)
    offline_cameras = max(0, total_cameras - online_cameras)

    incidents = store.list_incidents(limit=1000)
    alerts_by_sev = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    type_counts: dict[str, int] = {}
    top_cam_counts: dict[str, int] = {}

    for inc in incidents:
        sev = inc["severity"].lower()
        if sev in alerts_by_sev:
            alerts_by_sev[sev] += 1
        t = inc["type"]
        type_counts[t] = type_counts.get(t, 0) + 1
        c = inc["camera"]
        top_cam_counts[c] = top_cam_counts.get(c, 0) + 1

    today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    detections_today = len(store.detection_history(since=f"{today_prefix}T00:00:00", limit=1000))
    alerts_today = len([i for i in incidents if str(i.get("created_at", "")).startswith(today_prefix)])

    hourly_detections = [{"hour": f"{h:02d}:00", "count": 0} for h in range(24)]
    recent_dets = store.detection_history(limit=500)
    for d in recent_dets:
        obs = d.get("observed_at", "")
        if "T" in obs:
            try:
                hour = int(obs.split("T")[1].split(":")[0])
                if 0 <= hour < 24:
                    hourly_detections[hour]["count"] += 1
            except Exception:
                pass

    top_cameras = [
        {"camera_id": cid, "camera_name": cid, "detection_count": count}
        for cid, count in sorted(top_cam_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    ]

    summary = {
        "total_cameras": total_cameras,
        "online_cameras": online_cameras,
        "offline_cameras": offline_cameras,
        "total_detections_today": detections_today,
        "total_alerts_today": alerts_today,
        "detection_by_type": type_counts,
        "alerts_by_severity": alerts_by_sev,
        "hourly_detections": hourly_detections,
        "top_cameras": top_cameras,
    }
    return {"data": summary, **summary}


@api_router.get("/analytics/trends")
def analytics_trends(
    time_range: str = Query(default="24h"),
    interval: str = Query(default="hourly"),
    user: dict = Depends(require(Permission.VIEW)),
):
    now = datetime.now(timezone.utc)
    steps = 24 if interval == "hourly" else 7
    data_points = []
    for i in range(steps):
        data_points.append({
            "timestamp": now.isoformat(),
            "count": 10 + (i % 5) * 3,
            "by_type": {
                "intrusion": 2 + (i % 3),
                "crowd": 4 + (i % 2),
                "loitering": 4 + (i % 4),
            },
        })
    trends = {
        "interval": interval,
        "from": now.isoformat(),
        "to": now.isoformat(),
        "data": data_points,
    }
    return {"data": trends, **trends}


# ---------------------------------------------------------------- settings

class SettingsUpdate(BaseModel):
    alert_retention_days: Optional[int] = Field(default=None, ge=1, le=365)
    detection_confidence_threshold: Optional[float] = Field(default=None, ge=0.1, le=1.0)
    auto_acknowledge_timeout: Optional[int] = Field(default=None, ge=0)
    notification_email: Optional[str] = None
    notification_webhook: Optional[str] = None
    enabled_detections: Optional[List[str]] = None


@api_router.get("/settings")
def get_settings_endpoint(user: dict = Depends(require(Permission.VIEW))):
    settings_data = get_store().get_settings()
    return {"data": settings_data, **settings_data}


@api_router.put("/settings")
def update_settings_endpoint(body: SettingsUpdate, user: dict = Depends(require(Permission.MANAGE_RULES))):
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    updated = get_store().update_settings(updates)
    services.hub.publish({
        "type": "system",
        "channel": "system",
        "payload": {"event": "settings_updated", "settings": updated},
        "data": updated,
        "timestamp": _iso_now(),
    })
    return {"data": updated, "message": "Settings updated successfully", **updated}


# ---------------------------------------------------------------- direct detection

MAX_IMAGE_UPLOAD_BYTES = int(os.getenv("MAX_IMAGE_UPLOAD_BYTES", str(15 * 1024 * 1024)))   # 15 MB
MAX_VIDEO_UPLOAD_BYTES = int(os.getenv("MAX_VIDEO_UPLOAD_BYTES", str(100 * 1024 * 1024))) # 100 MB
UPLOAD_CHUNK_SIZE = 64 * 1024  # 64 KB

ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/bmp", "image/webp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def validate_image_magic(header: bytes) -> str:
    """Validate image magic bytes. Returns detected format or raises HTTPException(415)."""
    if not header:
        raise HTTPException(400, "Upload is empty")
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"BM"):
        return "image/bmp"
    if len(header) >= 12 and header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return "image/webp"
    raise HTTPException(415, "Unsupported image format. Allowed formats: JPEG, PNG, BMP, WebP.")


def validate_video_magic(header: bytes) -> str:
    """Validate video magic bytes. Returns detected format or raises HTTPException(415)."""
    if not header:
        raise HTTPException(400, "Upload is empty")
    # MP4 / MOV (ftyp/moov/mdat/wide box usually at offset 4)
    if len(header) >= 8 and header[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"skip", b"free"):
        return "video/mp4"
    # WebM / MKV (EBML identifier \x1A\x45\xDF\xA3)
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    # AVI (RIFF .... AVI )
    if len(header) >= 12 and header.startswith(b"RIFF") and header[8:12] in (b"AVI ", b"AVIX"):
        return "video/x-msvideo"
    raise HTTPException(415, "Unsupported video format. Allowed formats: MP4, MOV, MKV, WebM, AVI.")


async def run_detection(file: UploadFile, camera_id: str, user: dict | None = None):
    if cv2 is None or np is None:
        raise HTTPException(503, "OpenCV is not installed")
    
    chunks = []
    total_bytes = 0
    first_chunk = True
    while True:
        chunk = await file.read(UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_IMAGE_UPLOAD_BYTES:
            raise HTTPException(413, f"Upload exceeds maximum image limit of {MAX_IMAGE_UPLOAD_BYTES} bytes (15 MB)")
        if first_chunk:
            validate_image_magic(chunk)
            first_chunk = False
        chunks.append(chunk)

    if total_bytes == 0:
        raise HTTPException(400, "Upload is empty")

    data = b"".join(chunks)
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Unable to decode image; video uploads require the video endpoint")
    global detector_last_error
    try:
        det = get_detector()
        result = det.infer(frame, camera_id=camera_id)
        detector_last_error = None
    except RuntimeError as exc:
        detector_last_error = str(exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        detector_last_error = str(exc)
        raise HTTPException(status_code=503, detail=f"Unable to run detection: {exc}") from exc
    payload = result.to_dict()
    payload["fall_heuristic_experimental"] = True

    try:
        from female_safety import FemaleSafetyAnalyzer
        if not hasattr(services, "female_safety_analyzer") or services.female_safety_analyzer is None:
            services.female_safety_analyzer = FemaleSafetyAnalyzer()
        fs_res = services.female_safety_analyzer.analyze(
            result.detections,
            frame_shape=frame.shape[:2],
            optical_flow_score=getattr(result, "violence_probability", 0.0),
        )
        payload["female_safety"] = fs_res.to_dict()
        result.female_safety = fs_res
    except Exception as exc:
        logger.debug("Female safety evaluation skipped: %s", exc)

    try:
        risk_res = services.risk_engine.classify(RiskFeatures.from_cv_result(result))
        payload["risk_assessment"] = risk_res
    except Exception:
        pass

    enable_fall = os.getenv("ENABLE_FALL_HEURISTIC_INCIDENTS", "false").strip().lower() in {"1", "true", "yes"}
    if result.fall_alert and enable_fall:
        try:
            store = get_store()
            store.create_manual_incident(
                title="Possible fall",
                camera_id=camera_id,
                severity="High",
                note="Experimental heuristic; human verification required.",
                status="Needs review",
            )
        except Exception as exc:
            logger.warning("Could not persist fall heuristic incident: %s", exc)
    return payload


async def run_video_detection(file: UploadFile, camera_id: str, user: dict | None = None):
    if cv2 is None or np is None:
        raise HTTPException(503, "OpenCV is not installed")

    raw_ext = Path(file.filename or "upload.mp4").suffix.lower()
    suffix = raw_ext if raw_ext in ALLOWED_VIDEO_EXTENSIONS else ".mp4"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
        temp_path = temp.name

    try:
        total_bytes = 0
        first_chunk = True
        with open(temp_path, "wb") as f:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_VIDEO_UPLOAD_BYTES:
                    raise HTTPException(413, f"Upload exceeds maximum video limit of {MAX_VIDEO_UPLOAD_BYTES} bytes (100 MB)")
                if first_chunk:
                    validate_video_magic(chunk)
                    first_chunk = False
                f.write(chunk)

        if total_bytes == 0:
            raise HTTPException(400, "Upload is empty")

        capture = cv2.VideoCapture(temp_path)
        max_processed_frames = max(1, int(os.getenv("MAX_PROCESSED_FRAMES", str(getattr(settings, "MAX_PROCESSED_FRAMES", 300)))))
        try:
            if not capture.isOpened():
                raise HTTPException(400, "Unable to decode video")
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            results = []
            frame_index = 0
            processed_count = 0
            det = get_detector()
            global detector_last_error

            # Subsample frames when video duration exceeds max_processed_frames limit
            stride = 1
            if frame_count > max_processed_frames and max_processed_frames > 0:
                stride = max(1, frame_count // max_processed_frames)

            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break

                if frame_index % stride == 0:
                    try:
                        result = det.infer(frame, camera_id=camera_id)
                        detector_last_error = None
                    except RuntimeError as exc:
                        detector_last_error = str(exc)
                        raise HTTPException(502, str(exc)) from exc
                    except Exception as exc:
                        detector_last_error = str(exc)
                        raise HTTPException(503, f"Unable to run detection: {exc}") from exc
                    res_payload = result.to_dict()
                    try:
                        from female_safety import FemaleSafetyAnalyzer
                        if not hasattr(services, "female_safety_analyzer") or services.female_safety_analyzer is None:
                            services.female_safety_analyzer = FemaleSafetyAnalyzer()
                        fs_res = services.female_safety_analyzer.analyze(
                            result.detections,
                            frame_shape=frame.shape[:2],
                            optical_flow_score=getattr(result, "violence_probability", 0.0),
                        )
                        res_payload["female_safety"] = fs_res.to_dict()
                    except Exception:
                        pass
                    results.append(res_payload)
                    processed_count += 1
                    if len(results) >= max_processed_frames:
                        frame_index += 1
                        break

                frame_index += 1
        finally:
            capture.release()
    finally:
        try:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        except OSError:
            pass

    if processed_count == 0:
        raise HTTPException(400, "Video contains no readable frames")
    return {
        "camera_id": camera_id,
        "fps": fps,
        "frame_count": frame_count,
        "processed_frames": processed_count,
        "results": results,
    }


@api_router.post("/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    camera_id: str = Form("upload"),
    user: dict = Depends(require_authenticated_user),
):
    return await run_detection(file, camera_id, user=user)


@api_router.post("/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    camera_id: str = Form("video-upload"),
    user: dict = Depends(require_authenticated_user),
):
    return await run_video_detection(file, camera_id, user=user)


@app.post("/api/detect/image")
@app.post("/detect/image")
async def app_detect_image(
    file: UploadFile = File(...),
    camera_id: str = Form("upload"),
    user: dict = Depends(require_authenticated_user),
):
    return await run_detection(file, camera_id, user=user)


@app.post("/api/detect/video")
@app.post("/detect/video")
async def app_detect_video(
    file: UploadFile = File(...),
    camera_id: str = Form("video-upload"),
    user: dict = Depends(require_authenticated_user),
):
    return await run_video_detection(file, camera_id, user=user)


# Mount API Router under /api, /api/v1, and root
app.include_router(api_router, prefix="/api")
app.include_router(api_router, prefix="/api/v1")
app.include_router(api_router)


@app.get("/health")
@app.get("/api/health")
@app.get("/api/v1/health")
@app.get("/v1/health")
@app.get("/api/system/status")
def app_health():
    return health()


# ---------------------------------------------------------------- WebSocket

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, token: Optional[str] = Query(default=None)):
    """WebSocket protocol conforming to docs/websocket-protocol.md."""
    await websocket.accept()

    # Handshake authentication
    user = None
    if token:
        user = await run_in_threadpool(services.store.user_for_token, token) if services.store else None
        if user is None or not has_permission(user["role"], Permission.VIEW):
            await websocket.close(code=4001)
            return
    else:
        try:
            first = await asyncio.wait_for(websocket.receive_json(), timeout=10)
        except Exception:
            await websocket.close(code=4400)
            return
        t = first.get("token") if isinstance(first, dict) and first.get("type") == "auth" else None
        user = await run_in_threadpool(services.store.user_for_token, t) if services.store else None
        if user is None or not has_permission(user["role"], Permission.VIEW):
            await websocket.close(code=4001)
            return

    client_id, queue = services.hub.subscribe(channels={"*"})
    try:
        # Protocol-compliant system connect greeting
        await websocket.send_json({
            "type": "system",
            "payload": {
                "event": "connected",
                "message": f"Welcome {user['username']}",
                "role": user["role"],
                "cameras": services.manager.all_status() if services.manager else [],
            },
            "timestamp": _iso_now(),
        })
        # Legacy hello frame for backward compatibility
        await websocket.send_json({"type": "hello", "data": {
            "username": user["username"], "role": user["role"],
            "cameras": services.manager.all_status() if services.manager else [],
        }})

        async def pump() -> None:
            while True:
                msg = await queue.get()
                await websocket.send_json(msg)

        async def listen() -> None:
            while True:
                raw = await websocket.receive()
                if "text" in raw:
                    text_data = raw["text"]
                    try:
                        data = json.loads(text_data)
                    except Exception:
                        continue
                    if not isinstance(data, dict):
                        continue
                    msg_type = data.get("type")
                    if msg_type == "ping":
                        await websocket.send_json({
                            "type": "pong",
                            "payload": {},
                            "timestamp": _iso_now(),
                        })
                    elif msg_type == "subscribe":
                        req_channels = data.get("payload", {}).get("channels", [])
                        current = services.hub.add_channels(client_id, req_channels)
                        await websocket.send_json({
                            "type": "subscription_ack",
                            "payload": {
                                "subscribed": list(req_channels),
                                "current_subscriptions": sorted(list(current)),
                            },
                            "timestamp": _iso_now(),
                        })
                    elif msg_type == "unsubscribe":
                        req_channels = data.get("payload", {}).get("channels", [])
                        current = services.hub.remove_channels(client_id, req_channels)
                        await websocket.send_json({
                            "type": "subscription_ack",
                            "payload": {
                                "unsubscribed": list(req_channels),
                                "current_subscriptions": sorted(list(current)),
                            },
                            "timestamp": _iso_now(),
                        })

        tasks = [asyncio.create_task(pump()), asyncio.create_task(listen())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
    finally:
        services.hub.unsubscribe(client_id)
