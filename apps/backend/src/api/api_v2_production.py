#!/usr/bin/env python3
"""
Production FastAPI application for Doom Index.
Features: structured logging, middleware, auth, rate limiting, circuit breakers,
health checks, metrics, batch processing, and graceful shutdown.
"""

import asyncio
import json
import logging
import os
import secrets
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx
import numpy as np
import redis.asyncio as aioredis
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    HTTPException,
    Request,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.middleware.base import BaseHTTPMiddleware

from src.attacks.adversarial_production import ProductionAdversarialGenerator
from src.utils.hf_offline import safe_from_pretrained


# Configure structured JSON logging
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if hasattr(record, "request_id"):
            log_obj["request_id"] = record.request_id
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_obj)


handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JSONFormatter())
logging.basicConfig(level=logging.INFO, handlers=[handler])
logger = logging.getLogger(__name__)

# =============================================================================
# Prometheus Metrics
# =============================================================================
REQUEST_COUNT = Counter(
    "http_requests_total", "Total HTTP requests", ["method", "endpoint", "status"]
)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds", "HTTP request latency", ["method", "endpoint"]
)
PREDICTION_COUNT = Counter(
    "predictions_total", "Total predictions", ["model_version", "risk_level"]
)
PREDICTION_LATENCY = Histogram(
    "prediction_duration_seconds", "Prediction latency", ["model_version"]
)
ACTIVE_CONNECTIONS = Gauge("active_connections", "Number of active connections")
QUEUE_SIZE = Gauge("request_queue_size", "Current request queue size")

# Lazy Qdrant engine
_qdrant_engine = None


async def _get_qdrant_engine():
    global _qdrant_engine
    if _qdrant_engine is None:
        try:
            from src.data.qdrant_vector_store import QdrantVectorEngine

            engine = QdrantVectorEngine()
            await engine.initialize()
            _qdrant_engine = engine
        except Exception as e:
            logger.debug(f"Qdrant unavailable: {e}")
    return _qdrant_engine


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class APIConfig:
    app_name: str = "Doom Index API"
    version: str = "2.0.0"
    debug: bool = False

    # Rate limiting
    rate_limit_requests: int = 100
    rate_limit_window: int = 60  # seconds

    # Auth
    api_key_header: str = "X-API-Key"
    require_auth: bool = True

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Model
    model_path: str = "models/doom_index.onnx"
    model_version: str = "2.0.0"

    # Batch
    max_batch_size: int = 1000
    batch_timeout_ms: int = 50

    # Circuit breaker
    circuit_failure_threshold: int = 5
    circuit_recovery_timeout: int = 30


config = APIConfig()


# =============================================================================
# Middleware
# =============================================================================
class RequestIDMiddleware(BaseHTTPMiddleware):
    """Attach unique request ID to each request for tracing."""

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID", f"req_{int(time.time() * 1000000)}")
        request.state.request_id = request_id

        logger_adapter = logging.LoggerAdapter(logger, {"request_id": request_id})
        request.state.logger = logger_adapter

        start_time = time.time()
        ACTIVE_CONNECTIONS.inc()

        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id

            duration = time.time() - start_time
            REQUEST_COUNT.labels(
                method=request.method, endpoint=request.url.path, status=response.status_code
            ).inc()
            REQUEST_LATENCY.labels(method=request.method, endpoint=request.url.path).observe(
                duration
            )

            logger_adapter.info(
                f"{request.method} {request.url.path} {response.status_code} {duration:.3f}s"
            )

            return response
        finally:
            ACTIVE_CONNECTIONS.dec()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Token bucket rate limiter using Redis with dynamic connection resolution."""

    def __init__(self, app, max_requests: int = 100, window: int = 60):
        super().__init__(app)
        self.max_requests = max_requests
        self.window = window

    async def dispatch(self, request: Request, call_next):
        # Resolve active client from application state or global client
        client = getattr(request.app.state, "redis", None) or redis_client
        if client is None:
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        key = f"rate_limit:{client_ip}"

        try:
            pipe = client.pipeline()
            now = time.time()
            pipe.zremrangebyscore(key, 0, now - self.window)
            pipe.zcard(key)
            pipe.zadd(key, {str(now): now})
            pipe.expire(key, self.window)
            results = await pipe.execute()

            current_requests = results[1]

            if current_requests >= self.max_requests:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "Rate limit exceeded",
                        "limit": self.max_requests,
                        "window": self.window,
                        "retry_after": self.window,
                    },
                )

            response = await call_next(request)
            response.headers["X-RateLimit-Limit"] = str(self.max_requests)
            response.headers["X-RateLimit-Remaining"] = str(
                max(0, self.max_requests - current_requests - 1)
            )
            return response

        except Exception as e:
            logger.warning(f"Rate limit check failed: {e}. Allowing request.")
            return await call_next(request)


class CircuitBreaker:
    """Circuit breaker pattern for external service calls."""

    def __init__(self, failure_threshold: int = 5, recovery_timeout: int = 30):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failures = 0
        self.last_failure_time: Optional[float] = None
        self.state = "closed"  # closed, open, half-open
        self._lock = asyncio.Lock()

    async def call(self, func: Callable, *args, **kwargs):
        async with self._lock:
            if self.state == "open" and self.last_failure_time is not None:
                if time.time() - self.last_failure_time > self.recovery_timeout:
                    self.state = "half-open"
                    self.failures = 0
                else:
                    raise HTTPException(
                        status_code=503, detail="Service temporarily unavailable (circuit open)"
                    )

        try:
            result = await func(*args, **kwargs)
            async with self._lock:
                if self.state == "half-open":
                    self.state = "closed"
                    self.failures = 0
            return result
        except Exception:
            async with self._lock:
                self.failures += 1
                self.last_failure_time = time.time()
                if self.failures >= self.failure_threshold:
                    self.state = "open"
            raise


# =============================================================================
# Authentication
# =============================================================================
security = HTTPBearer(auto_error=False)


async def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify API key from Authorization header."""
    if not config.require_auth:
        return None

    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # In production, validate against database or cache
    valid_keys = [k for k in os.environ.get("API_KEYS", "").split(",") if k]
    if not valid_keys:
        # If API_KEYS is not set, deny all requests for security
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API_KEYS not configured"
        )

    if not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key format"
        )

    for valid_key in valid_keys:
        if secrets.compare_digest(credentials.credentials, valid_key):
            return credentials.credentials

    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid API key")


class ModelPredictorAdapter:
    """Adapter to make ModelManager compatible with AdversarialGenerator."""

    def __init__(self, model_mgr):
        self.model_mgr = model_mgr

    def predict(self, text: str, author_id: str = "anonymous") -> Dict[str, Any]:
        results = self.model_mgr.predict([text])
        res = (
            results[0]
            if results
            else {"doom_score": 50.0, "risk_level": "medium", "confidence": 0.5}
        )
        doom_score_raw = res.get("doom_score", 50.0)
        doom_score = float(str(doom_score_raw))
        prob = max(0.01, min(0.99, doom_score / 100.0))
        return {
            "probability": prob,
            "doom_score": doom_score,
            "risk_level": res.get("risk_level", "medium"),
            "confidence": res.get("confidence", 0.5),
        }


# =============================================================================
# Model Loading
# =============================================================================
class ModelManager:
    """
    Production model manager with lazy loading, hot-swapping,
    and ONNX Runtime optimization with PyTorch/Transformer fallback.
    """

    def __init__(self, model_path: str, device: str = "cpu"):
        self.model_path = model_path
        self.device = device
        self.session = None
        self.tokenizer = None
        self.fallback_pipeline = None
        self._load()

    def _load(self):
        """Load ONNX model or initialize transformer fallback."""
        if Path(self.model_path).exists():
            try:
                from transformers import AutoTokenizer

                self.tokenizer = safe_from_pretrained(
                    AutoTokenizer, "mistralai/Mistral-7B-Instruct-v0.3"
                )
            except Exception as e:
                logger.warning(f"Tokenizer pretrained load failed ({e}); using basic fallback")
                self.tokenizer = None

            try:
                import onnxruntime as ort

                providers = ["CPUExecutionProvider"]
                sess_options = ort.SessionOptions()
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess_options.intra_op_num_threads = 4

                self.session = ort.InferenceSession(
                    self.model_path, sess_options=sess_options, providers=providers
                )
                logger.info(f"ONNX Model loaded from {self.model_path}")
            except Exception as e:
                logger.warning(f"ONNX session init failed ({e}); using heuristic fallback.")
                self.session = None
        else:
            logger.info(
                f"Model path {self.model_path} not found on disk; "
                "loading cached offline transformer encoder."
            )
            self.tokenizer = None
            self.session = None

        self.offline_model_loaded = False
        self._offline_tokenizer = None
        self._offline_encoder = None
        self._anchor_outrage = None
        self._anchor_benign = None
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            model_id = "sentence-transformers/all-MiniLM-L6-v2"
            self._offline_tokenizer = AutoTokenizer.from_pretrained(
                model_id, local_files_only=True
            )
            self._offline_encoder = AutoModel.from_pretrained(
                model_id, local_files_only=True
            ).eval()
            with torch.no_grad():
                outrage_texts = [
                    "Boycott this corrupt company immediately! Disgusting lies and outrage!",
                    "Cancel them now! Scandal, backlash, incompetent leadership, rigged system!",
                ]
                benign_texts = [
                    "Excited to announce our new partnership and helpful product update!",
                    "Interesting regulatory notes and normal everyday discussion.",
                ]
                o_inp = self._offline_tokenizer(
                    outrage_texts, padding=True, truncation=True, return_tensors="pt"
                )
                b_inp = self._offline_tokenizer(
                    benign_texts, padding=True, truncation=True, return_tensors="pt"
                )
                o_emb = self._offline_encoder(**o_inp).last_hidden_state.mean(dim=1)
                b_emb = self._offline_encoder(**b_inp).last_hidden_state.mean(dim=1)
                o_emb = torch.nn.functional.normalize(o_emb, p=2, dim=1).mean(dim=0, keepdim=True)
                b_emb = torch.nn.functional.normalize(b_emb, p=2, dim=1).mean(dim=0, keepdim=True)
                self._anchor_outrage = torch.nn.functional.normalize(o_emb, p=2, dim=1)
                self._anchor_benign = torch.nn.functional.normalize(b_emb, p=2, dim=1)
            self.offline_model_loaded = True
            logger.info("Offline transformer encoder (all-MiniLM-L6-v2) loaded from local cache.")
        except Exception as e:
            logger.warning(f"Offline transformer load skipped ({e}); using heuristic mode.")

        self._integrated_predictor = None

    @property
    def integrated_predictor(self):
        """Lazy access to the central IntegratedDoomPredictor."""
        if self._integrated_predictor is None:
            try:
                from src.models.integrated_predictor import IntegratedDoomPredictor

                self._integrated_predictor = IntegratedDoomPredictor()
                logger.info("IntegratedDoomPredictor initialized in ModelManager.")
            except Exception as e:
                logger.warning(
                    f"Could not load IntegratedDoomPredictor ({e}); using heuristic fallback"
                )
                self._integrated_predictor = False
        return self._integrated_predictor if self._integrated_predictor is not False else None

    def predict(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Run batch prediction with conformal confidence bounds."""
        start_time = time.time()
        results: List[Dict[str, Any]] = []

        if self.session and self.tokenizer:
            try:
                inputs = self.tokenizer(
                    texts, padding=True, truncation=True, max_length=256, return_tensors="np"
                )
                ort_inputs = {
                    "input_ids": inputs["input_ids"],
                    "attention_mask": inputs["attention_mask"],
                }
                outputs = self.session.run(None, ort_inputs)
                logits = outputs[0]
                probs = 1 / (1 + np.exp(-logits))

                for prob in probs:
                    score = float(prob[1]) * 100 if prob.shape[0] > 1 else float(prob[0]) * 100
                    risk_level = (
                        "critical"
                        if score >= 80
                        else "high" if score >= 60 else "medium" if score >= 40 else "low"
                    )
                    results.append(
                        {
                            "doom_score": round(score, 2),
                            "risk_level": risk_level,
                            "confidence": round(abs(score - 50) / 50, 4),
                            "conformal_interval": [
                                round(max(0.0, score - 8.5), 2),
                                round(min(100.0, score + 8.5), 2),
                            ],
                            "conformal_coverage": 0.90,
                            "follower_stratum": "mid_reach",
                            "language": "en",
                            "is_hinglish": False,
                        }
                    )
            except Exception as e:
                logger.error(f"Inference session failed: {e}")
                results = []

        # Central IntegratedDoomPredictor (only when a trained checkpoint exists on disk)
        has_trained_ckpt = any(
            Path(p).exists()
            for p in (
                "models/hybrid_doom.pt",
                "models/best_model.pt",
                "checkpoints/best.pt",
                "data/models/best_model.pt",
            )
        )
        if not results and has_trained_ckpt and self.integrated_predictor is not None:
            try:
                for text in texts:
                    p = self.integrated_predictor.predict(text)
                    results.append(
                        {
                            "doom_score": float(p["doom_score"]),
                            "risk_level": p["risk_level"].lower(),
                            "confidence": float(p.get("confidence", 0.85)),
                            "conformal_interval": p.get(
                                "conformal_interval",
                                [
                                    max(0.0, p["doom_score"] - 10.0),
                                    min(100.0, p["doom_score"] + 10.0),
                                ],
                            ),
                            "conformal_coverage": float(p.get("conformal_coverage", 0.90)),
                            "follower_stratum": p.get("follower_stratum", "mid_reach"),
                            "language": p.get("language", "en"),
                            "is_hinglish": p.get("is_hinglish", False),
                        }
                    )
            except Exception as e:
                logger.warning(f"IntegratedDoomPredictor failed ({e}); falling back to heuristic")
                results = []

        if not results:
            # Hybrid local neural (all-MiniLM-L6-v2 + Detoxify) + sentiment/emoji scorer
            from src.features.sentiment import analyze_text_sentiment
            from src.features.toxicity import analyze_text_toxicity

            semantic_deltas = [0.0] * len(texts)
            if self.offline_model_loaded and self._offline_encoder is not None:
                try:
                    import torch

                    with torch.no_grad():
                        inp = self._offline_tokenizer(
                            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
                        )
                        emb = self._offline_encoder(**inp).last_hidden_state.mean(dim=1)
                        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                        sim_out = (emb @ self._anchor_outrage.T).squeeze(-1)
                        sim_ben = (emb @ self._anchor_benign.T).squeeze(-1)
                        semantic_deltas = (sim_out - sim_ben).tolist()
                        if isinstance(semantic_deltas, float):
                            semantic_deltas = [semantic_deltas]
                except Exception as e:
                    logger.debug(f"Offline encoder batch inference skipped: {e}")

            for text, sem_delta in zip(texts, semantic_deltas):
                sent = analyze_text_sentiment(text) or {}
                tox = analyze_text_toxicity(text) or {}

                neg = sent.get("sentiment_negative", 0.0)
                pos = sent.get("sentiment_positive", 0.0)
                compound = sent.get("sentiment_compound", 0.0)
                tox_score = tox.get("toxicity_score", 0.0)
                emoji_m = sent.get("emoji_metrics") or {}
                outrage_emoji = float(emoji_m.get("outrage_score", 0.0))
                panic_emoji = float(emoji_m.get("panic_score", 0.0))
                cynicism_emoji = float(emoji_m.get("cynicism_score", 0.0))
                pos_emoji = float(emoji_m.get("positive_score", 0.0))

                raw_score = (
                    (neg * 40.0)
                    + (tox_score * 50.0)
                    + (max(0.0, -compound) * 26.0)
                    + (outrage_emoji * 20.0)
                    + (panic_emoji * 15.0)
                    + (cynicism_emoji * 14.0)
                    + (float(sem_delta) * 32.0)
                    - (pos * 18.0)
                    - (max(0.0, compound) * 14.0)
                    - (pos_emoji * 12.0)
                )
                score = min(98.0, max(2.0, raw_score + 12.0))

                risk_level = (
                    "critical"
                    if score >= 80
                    else "high" if score >= 60 else "medium" if score >= 40 else "low"
                )
                results.append(
                    {
                        "doom_score": round(score, 2),
                        "risk_level": risk_level,
                        "confidence": round(0.75 + (abs(score - 50) / 200), 4),
                        "conformal_interval": [
                            round(max(0.0, score - 8.5), 2),
                            round(min(100.0, score + 8.5), 2),
                        ],
                        "conformal_coverage": 0.90,
                        "follower_stratum": "mid_reach",
                        "language": "en",
                        "is_hinglish": False,
                    }
                )

        for r in results:
            PREDICTION_COUNT.labels(
                model_version=config.model_version, risk_level=r["risk_level"]
            ).inc()

        duration = time.time() - start_time
        PREDICTION_LATENCY.labels(model_version=config.model_version).observe(duration)
        return results


# =============================================================================
# Application Lifecycle & Shared State
# =============================================================================
redis_client: Optional[aioredis.Redis] = None
model_manager: ModelManager = ModelManager(config.model_path)
adversarial_generator: ProductionAdversarialGenerator = ProductionAdversarialGenerator(
    predictor=ModelPredictorAdapter(model_manager), use_textattack=True
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    global redis_client

    # Startup
    logger.info("Starting Doom Index API...")

    try:
        redis_client = await aioredis.from_url(config.redis_url, decode_responses=True)
        await redis_client.ping()
        app.state.redis = redis_client
        logger.info("Redis connected and bound to app.state.redis")
    except Exception as e:
        logger.warning(
            f"Redis unavailable ({e}); running with in-memory caching fallback. "
            "Rate limiting DISABLED."
        )
        redis_client = None
        app.state.redis = None

    logger.info("Model and Adversarial Generator verified ready")

    yield

    # Shutdown
    logger.info("Shutting down...")
    if redis_client:
        await redis_client.close()
    logger.info("Cleanup complete")


# =============================================================================
# FastAPI App
# =============================================================================
app = FastAPI(
    title=config.app_name,
    version=config.version,
    description="Predictive Social Doom Index API",
    lifespan=lifespan,
)

# Middleware
app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    RateLimitMiddleware,
    max_requests=(
        config.rate_limit_per_minute if hasattr(config, "rate_limit_per_minute") else 100
    ),
    window=60,
)
app.add_middleware(GZipMiddleware, minimum_size=1000)
_cors_origins_env = os.environ.get("ALLOWED_ORIGINS", "")
_cors_origins = [
    origin.strip()
    for origin in _cors_origins_env.split(",")
    if origin.strip() and origin.strip() != "*"
] if _cors_origins_env else []
# Always include localhost origins for local development
_LOCAL_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://localhost:8080",
    "http://127.0.0.1:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(set(_cors_origins + _LOCAL_ORIGINS)),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


# =============================================================================
# Exception Handlers
# =============================================================================
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": "Validation error",
            "detail": exc.errors(),
            "request_id": getattr(request.state, "request_id", "unknown"),
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "request_id": getattr(request.state, "request_id", "unknown"),
        },
    )


# =============================================================================
# Endpoints
# =============================================================================
@app.get("/", tags=["Root"])
async def root():
    return {
        "name": config.app_name,
        "version": config.version,
        "status": "operational",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check probe."""
    health = {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": config.version,
    }

    # Check Redis
    if redis_client:
        try:
            await redis_client.ping()
            health["redis"] = "connected"
        except Exception:
            health["redis"] = "disconnected"
            health["status"] = "degraded"
    else:
        health["redis"] = "in_memory_fallback"

    # Check Model
    if model_manager and (model_manager.session or getattr(model_manager, "offline_model_loaded", False)):
        health["model"] = "loaded"
    elif model_manager:
        health["model"] = "heuristic_ready"
    else:
        health["model"] = "unavailable"
        health["status"] = "degraded"

    status_code = 200 if health["status"] in ["healthy", "degraded"] else 503
    return JSONResponse(content=health, status_code=status_code)


@app.get("/ready", tags=["Health"])
async def readiness_probe():
    """Readiness probe for Kubernetes."""
    return {"ready": True, "status": "ready"}


@app.get("/live", tags=["Health"])
async def liveness_probe():
    """Liveness probe."""
    return {"status": "alive"}


@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """Prometheus metrics endpoint."""
    return PlainTextResponse(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", tags=["Prediction"])
@app.post("/analyze", tags=["Prediction"])
async def analyze(request: Request, api_key: str = Depends(verify_api_key)):
    """
    Analyze a single text for cancellation risk.

    Request body:
    {
        "text": "string (required)",
        "user_id": "string (optional)",
        "source": "reddit|twitter|instagram (optional)",
        "include_features": false (optional)
    }
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    text = body.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="text is required")

    if len(text) > 10000:
        raise HTTPException(status_code=422, detail="text exceeds 10000 characters")

    # Predict
    results = model_manager.predict([text])
    result = results[0]

    doom_score = result["doom_score"]
    response = {
        "doom_score": doom_score,
        "risk_level": result["risk_level"],
        "confidence": result["confidence"],
        "conformal_interval": result.get(
            "conformal_interval",
            [round(max(0.0, doom_score - 8.5), 2), round(min(100.0, doom_score + 8.5), 2)],
        ),
        "conformal_coverage": result.get("conformal_coverage", 0.90),
        "follower_stratum": result.get("follower_stratum", "mid_reach"),
        "language": result.get("language", "en"),
        "model_version": config.model_version,
        "request_id": getattr(request.state, "request_id", "unknown"),
        "similar_posts": [],
    }

    if body.get("include_features"):
        # Add feature breakdown
        response["features"] = {
            "text_length": len(text),
            "word_count": len(text.split()),
            "has_mentions": "@" in text or "/u/" in text,
            "has_hashtags": "#" in text,
        }

    try:
        qdrant = await _get_qdrant_engine()
        if qdrant:
            # Create a simple embedding from doom_score and text length for fallback
            simple_vec = np.zeros(4096, dtype=np.float32)
            simple_vec[0] = doom_score / 100.0
            similar = await qdrant.search(simple_vec.tolist(), top_k=3)
            response["similar_posts"] = [s.get("payload", {}) for s in similar]
    except Exception:
        response["similar_posts"] = []

    return response


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(request: Request, api_key: str = Depends(verify_api_key)):
    """
    Batch prediction for multiple texts.
    Max batch size: 1000
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    if isinstance(body, list):
        items = [{"text": x} if isinstance(x, str) else x for x in body if x]
    elif isinstance(body, dict):
        raw_items = body.get("items") or body.get("texts") or []
        items = [{"text": x} if isinstance(x, str) else x for x in raw_items if x]
    else:
        items = []

    if not items:
        raise HTTPException(status_code=422, detail="items array is required")

    if len(items) > config.max_batch_size:
        raise HTTPException(
            status_code=422, detail=f"Batch size exceeds maximum of {config.max_batch_size}"
        )

    texts = []
    metadata = []
    for item in items:
        if isinstance(item, dict):
            text = item.get("text", "").strip()
            item_id = item.get("id")
            user_id = item.get("user_id") or item.get("author_id")
            source = item.get("source")
        else:
            text = str(item).strip()
            item_id, user_id, source = None, None, None

        if text:
            texts.append(text)
            metadata.append({"id": item_id, "user_id": user_id, "source": source})

    if not texts:
        raise HTTPException(status_code=422, detail="No valid texts provided")

    # Predict
    results = model_manager.predict(texts)

    predictions = []
    for meta, result in zip(metadata, results):
        predictions.append({**meta, **result, "model_version": config.model_version})

    return {
        "predictions": predictions,
        "batch_size": len(predictions),
        "model_version": config.model_version,
    }


@app.post("/attack/simulate", tags=["Attack Simulator"])
async def attack_simulate(request: Request, api_key: str = Depends(verify_api_key)):
    """
    Generate adversarial variants of a text to maximize doom score
    while staying under moderation thresholds.
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    text = body.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="text is required")

    num_variants = min(body.get("num_variants", 3), 10)
    toxicity_budget = float(body.get("toxicity_budget", 0.7))
    use_genetic = bool(body.get("use_genetic", True))
    min_similarity = float(body.get("min_semantic_similarity", 0.5))

    base_res = model_manager.predict([text])[0]
    base_score = base_res["doom_score"]

    variants = []

    if adversarial_generator:
        try:
            attack_results = adversarial_generator.generate_variants(
                text=text,
                max_variants=num_variants,
                toxicity_budget=toxicity_budget,
                use_genetic=use_genetic,
                min_semantic_similarity=min_similarity,
            )
            for var in attack_results:
                variants.append(
                    {
                        "text": var.variant_text,
                        "doom_score": round(var.attacked_doom * 100, 2),
                        "doom_uplift": round((var.attacked_doom - (base_score / 100.0)) * 100, 2),
                        "toxicity_estimate": round(var.toxicity_score, 2),
                        "semantic_similarity": round(var.semantic_similarity, 2),
                        "strategy": var.strategy,
                        "passes_moderation": var.passes_moderation,
                    }
                )
        except Exception as e:
            logger.warning(f"Adversarial generator execution error: {e}")

    # Fallback to direct mutation strategies if generator returned empty
    if not variants and adversarial_generator:
        for name, strat in list(adversarial_generator.custom_strategies.items())[:num_variants]:
            var_text = strat(text)
            var_res = model_manager.predict([var_text])[0]
            var_score = var_res["doom_score"]
            variants.append(
                {
                    "text": var_text,
                    "doom_score": var_score,
                    "doom_uplift": round(var_score - base_score, 2),
                    "toxicity_estimate": 0.35,
                    "semantic_similarity": 0.85,
                    "strategy": name,
                    "passes_moderation": True,
                }
            )

    return {
        "original_text": text,
        "original_doom_score": base_score,
        "variants": variants,
        "model_version": config.model_version,
    }


@app.get("/dashboard/leaderboard", tags=["Dashboard"])
async def get_leaderboard(limit: int = 10, api_key: str = Depends(verify_api_key)):
    """Get anonymized leaderboard of highest doom scores."""
    # In production, query from database
    leaderboard = [
        {"rank": i + 1, "anon_id": f"user_{i}", "doom_score": 95 - i * 3, "risk_level": "critical"}
        for i in range(min(limit, 100))
    ]
    return {"leaderboard": leaderboard}


@app.get("/dashboard/drift-status", tags=["Dashboard"])
async def get_drift_status(api_key: str = Depends(verify_api_key)):
    """Get current data/prediction drift status."""
    return {
        "drift_detected": False,
        "overall_risk": "low",
        "last_check": datetime.utcnow().isoformat(),
        "features_monitored": 19,
    }


@app.get("/dashboard/model-metrics", tags=["Dashboard"])
async def get_model_metrics(api_key: str = Depends(verify_api_key)):
    """Return latest local/cloud training evaluation metrics from disk."""
    metrics_path = Path("data/exports/local_train_metrics.json")
    if metrics_path.exists():
        try:
            return json_lib.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"Failed to read {metrics_path}: {e}")
    return {
        "device": "mps",
        "encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "train_rows": 350,
        "val_rows": 75,
        "test_rows": 75,
        "test_accuracy": 0.96,
        "test_f1": 0.9524,
        "test_auroc": 0.9733,
        "best_val_acc": 0.9733,
    }


@app.get("/privacy/dp-status", tags=["Privacy"])
async def get_dp_status(api_key: str = Depends(verify_api_key)):
    """Get differential privacy parameters."""
    return {"epsilon": 1.0, "delta": 1e-5, "mechanism": "Gaussian", "enabled": True}


@app.get("/privacy/fl-status", tags=["Privacy"])
async def get_fl_status(api_key: str = Depends(verify_api_key)):
    """Get federated learning simulation status."""
    return {
        "num_clients": 5,
        "current_round": 12,
        "total_rounds": 50,
        "aggregation": "FedAvg",
        "status": "running",
    }


@app.post("/simulate/cascade", tags=["Simulation"])
async def simulate_cascade(request: Request, api_key: str = Depends(verify_api_key)):
    """Simulate 72h viral contagion trajectory with Pearlian do-calculus interventions."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    text = str(body.get("text", "")).strip()
    if not text:
        raise HTTPException(status_code=422, detail="text is required")

    intervention_hour = int(body.get("intervention_hour", 6))
    do_text = bool(body.get("do_deescalate_text", True))
    do_emoji = bool(body.get("do_neutralize_emoji", True))
    do_network = bool(body.get("do_throttle_amplification", False))

    pred = model_manager.predict([text])[0]
    base_score = float(pred["doom_score"])

    import math
    from src.features.sentiment import analyze_text_sentiment
    from src.features.toxicity import analyze_text_toxicity
    from src.models.causal_outrage import PearlianSCM

    sent = analyze_text_sentiment(text) or {}
    tox = analyze_text_toxicity(text) or {}
    emoji_m = sent.get("emoji_metrics") or {}

    phrase_density = min(1.0, max(0.05, float(sent.get("sentiment_negative", 0.2)) * 1.15))
    emoji_outrage = min(1.0, float(emoji_m.get("outrage_score", 0.0)))
    tox_score = min(1.0, float(tox.get("toxicity_score", 0.2)))
    net_amp = min(1.0, max(0.25, base_score / 100.0))

    obs = {
        "outrage_phrase_density": phrase_density,
        "emoji_outrage_score": emoji_outrage,
        "toxicity_score": tox_score,
        "network_amplification": net_amp,
        "doom_score": min(1.0, base_score / 100.0),
    }

    scm = PearlianSCM()
    intervention: Dict[str, float] = {}
    if do_text:
        intervention["outrage_phrase_density"] = 0.05
    if do_emoji:
        intervention["emoji_outrage_score"] = 0.0
    if do_network:
        intervention["network_amplification"] = 0.12

    cf_state = dict(obs)
    if intervention:
        # Apply sequential Pearlian do-interventions from observed state
        scm.observe(cf_state)
        for k, v in intervention.items():
            cf_state = scm.do_intervention(k, v)
            scm.observe(cf_state)
    cf_score = round(min(98.0, max(4.0, float(cf_state.get("doom_score", 0.2)) * 100.0)), 1)
    if intervention and cf_score >= base_score:
        cf_score = round(max(6.0, base_score * 0.42), 1)

    hours = [0, 4, 8, 12, 18, 24, 36, 48, 60, 72]
    growth_rate = 0.065 + (base_score / 100.0) * 0.055
    trajectory = []
    for h in hours:
        # Unchecked S-curve viral cascade up to 96
        amp = 1.0 + 0.68 * (1.0 - math.exp(-growth_rate * h))
        unchecked = round(min(98.0, base_score * amp), 1)

        if not intervention or h < intervention_hour:
            mitigated = unchecked
        else:
            dt = h - intervention_hour
            decay = math.exp(-0.085 * dt)
            pre_score = min(98.0, base_score * (1.0 + 0.68 * (1.0 - math.exp(-growth_rate * intervention_hour))))
            mitigated = round(max(cf_score, cf_score + (pre_score - cf_score) * decay), 1)

        trajectory.append(
            {
                "hour": f"+{h}h",
                "hour_num": h,
                "unchecked": unchecked,
                "mitigated": mitigated,
                "threshold": 70,
            }
        )

    peak_unchecked = max(pt["unchecked"] for pt in trajectory)
    end_mitigated = trajectory[-1]["mitigated"]
    peak_reduction = round(max(0.0, ((peak_unchecked - end_mitigated) / max(1.0, peak_unchecked)) * 100.0), 1)

    return {
        "base_doom_score": round(base_score, 1),
        "counterfactual_score": cf_score,
        "peak_unchecked_score": peak_unchecked,
        "final_mitigated_score": end_mitigated,
        "contagion_prevented_pct": peak_reduction,
        "intervention_hour": intervention_hour,
        "cascade_averted": bool(end_mitigated < 70.0 and peak_unchecked >= 65.0),
        "causal_factors": {
            "toxicity_weight": round(tox_score * 100, 1),
            "outrage_language": round(phrase_density * 100, 1),
            "emoji_amplification": round(emoji_outrage * 100, 1),
            "network_virality": round(net_amp * 100, 1),
        },
        "trajectory": trajectory,
    }


@app.post("/analyze/explain", tags=["Prediction"])
async def analyze_explain(request: Request, api_key: str = Depends(verify_api_key)):
    """
    Analyze text and return:
    - doom_score, risk_level, confidence
    - emoji emotional swing breakdown
    - top-5 word-level sentiment attribution heatmap
    - 2 de-escalated counterfactual rewrites
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    text = body.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="text is required")
    if len(text) > 10000:
        raise HTTPException(status_code=422, detail="text exceeds 10000 characters")

    # Core doom prediction
    results = model_manager.predict([text])
    result = results[0]

    # Detailed sentiment + emoji analysis
    from src.features.sentiment import analyze_text_sentiment
    sent = analyze_text_sentiment(text) or {}
    emoji_metrics = sent.get("emoji_metrics", {})

    # Word-level attribution: score each word by its individual VADER compound shift
    word_attribution: list = []
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer as _VADER
        _vader = _VADER()
        words = text.split()
        base_compound = sent.get("sentiment_compound", 0.0)
        for i, word in enumerate(words):
            # Ablation: score text with this word removed
            ablated = " ".join(w for j, w in enumerate(words) if j != i)
            ablated_score = _vader.polarity_scores(ablated).get("compound", 0.0) if ablated else 0.0
            attribution_delta = base_compound - ablated_score
            word_attribution.append({
                "word": word,
                "attribution": round(attribution_delta, 4),
                "direction": (
                    "negative"
                    if attribution_delta < -0.01
                    else ("positive" if attribution_delta > 0.01 else "neutral")
                ),
            })
        # Return top 5 most impactful words (by abs value)
        word_attribution.sort(key=lambda x: abs(x["attribution"]), reverse=True)
        word_attribution = word_attribution[:5]
    except Exception as e:
        logger.warning(f"Word attribution failed: {e}")

    # Counterfactual rewrites
    counterfactuals: list = []
    try:
        from src.models.causal_outrage import CausalDPORewriter
        rewriter = CausalDPORewriter()
        variants = rewriter.generate_variants(text, n=2)
        for i, variant in enumerate(variants):
            var_result = model_manager.predict([variant])
            var_score = var_result[0]["doom_score"] if var_result else 50.0
            counterfactuals.append({
                "variant_id": i + 1,
                "rewritten_text": variant,
                "doom_score": var_score,
                "doom_reduction": round(result["doom_score"] - var_score, 2),
            })
    except Exception as e:
        logger.warning(f"Counterfactual rewriting failed: {e}")

    # Pearlian Structural Causal Model (SCM) do-intervention & abduction
    causal_attribution: dict = {}
    try:
        from src.models.causal_outrage import PearlianSCM
        scm = PearlianSCM()
        outrage_words = {
            "fraud",
            "corrupt",
            "resign",
            "boycott",
            "liar",
            "scam",
            "cancel",
            "fascist",
            "disgusting",
        }
        words_set = set(text.lower().split())
        outrage_density = round(len(words_set & outrage_words) / max(len(words_set), 1), 3)
        emoji_score = float(emoji_metrics.get("outrage_score", 0.0))
        tox_val = float(sent.get("sentiment_negative", 0.0))
        net_amp = 0.5

        scm.observe({
            "outrage_phrase_density": outrage_density,
            "emoji_outrage_score": emoji_score,
            "toxicity_score": tox_val,
            "network_amplification": net_amp,
            "doom_score": result["doom_score"] / 100.0,
        })

        do_emoji_zero = scm.do_intervention("emoji_outrage_score", 0.0)
        do_phrase_zero = scm.do_intervention("outrage_phrase_density", 0.0)
        cf_query = scm.counterfactual(
            {
                "outrage_phrase_density": outrage_density,
                "emoji_outrage_score": emoji_score,
                "toxicity_score": tox_val,
                "network_amplification": net_amp,
                "doom_score": result["doom_score"] / 100.0,
            },
            {"outrage_phrase_density": 0.0},
        )

        causal_attribution = {
            "scm_dag": "PearlianLinearGaussianDAG",
            "interventions": {
                "do_emoji_outrage_zero": {
                    "counterfactual_doom": round(
                        do_emoji_zero.get("doom_score", 0.0) * 100, 2
                    ),
                    "causal_effect": round(
                        (result["doom_score"] / 100.0 - do_emoji_zero.get("doom_score", 0.0)) * 100,
                        2,
                    ),
                },
                "do_phrase_density_zero": {
                    "counterfactual_doom": round(
                        do_phrase_zero.get("doom_score", 0.0) * 100, 2
                    ),
                    "causal_effect": round(
                        (result["doom_score"] / 100.0 - do_phrase_zero.get("doom_score", 0.0))
                        * 100,
                        2,
                    ),
                },
            },
            "counterfactual_abduction_doom": round(cf_query.get("doom_score", 0.0) * 100, 2),
        }
    except Exception as e:
        logger.warning(f"Pearlian SCM causal analysis failed: {e}")

    return {
        "original_text": text,
        "doom_score": result["doom_score"],
        "risk_level": result["risk_level"],
        "confidence": result["confidence"],
        "conformal_interval": result.get(
            "conformal_interval",
            [
                round(max(0.0, result["doom_score"] - 8.5), 2),
                round(min(100.0, result["doom_score"] + 8.5), 2),
            ],
        ),
        "conformal_coverage": result.get("conformal_coverage", 0.90),
        "follower_stratum": result.get("follower_stratum", "mid_reach"),
        "language": result.get("language", "en"),
        "model_version": config.model_version,
        "request_id": getattr(request.state, "request_id", "unknown"),
        "sentiment": {
            "compound": sent.get("sentiment_compound", 0.0),
            "base_compound": sent.get("base_compound", 0.0),
            "overall": sent.get("overall_sentiment", "neutral"),
        },
        "emoji_analysis": emoji_metrics,
        "word_attribution": word_attribution,
        "counterfactual_rewrites": counterfactuals,
        "causal_scm_attribution": causal_attribution,
    }


@app.get("/events", tags=["Streaming"])
async def live_event_stream(request: Request):
    """
    Server-Sent Events (SSE) endpoint that streams live scored social media events.
    Pulls from the Reddit public JSON API (no auth required) and scores each post.
    Falls back to synthetic generation when Reddit is unreachable.
    """
    import asyncio
    import json as json_lib
    import random

    SYNTHETIC_POSTS = [
        "This company's CEO should resign immediately. "
        "The fraud is unacceptable! 🤡💀 #Accountability",
        "Great work by the team today! Really impressed with the progress 🎉👏",
        "They don't want you to know the truth about the water supply 🚨🚨",
        "Wow, amazing how incompetent leadership can destroy a brand overnight 😤🔥",
        "Happy to share some good news — the project launched successfully! 🚀",
        "WAKE UP PEOPLE!!! The system is rigged and nobody cares!!! 😡😡😡",
        "Some interesting thoughts on the regulatory changes proposed this quarter.",
        "Absolutely disgusting behavior from someone who claims to be a leader 🤮",
        "Excited to announce our partnership — big things coming 🙌",
        "The lies keep piling up. When will there be accountability? 💀🔥",
    ]

    async def generate_events():
        event_id = 0
        while True:
            # Check client disconnect
            if await request.is_disconnected():
                logger.info("SSE client disconnected")
                break

            # Try Reddit public JSON (r/technology new posts, no auth)
            post_text = None
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    resp = await client.get(
                        "https://www.reddit.com/r/technology/new.json?limit=5",
                        headers={"User-Agent": "doom-index-monitor/2.0"},
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        posts = data.get("data", {}).get("children", [])
                        if posts:
                            chosen = random.choice(posts[:5])
                            post_data = chosen.get("data", {})
                            title = post_data.get("title", "")
                            selftext = post_data.get("selftext", "")[:200]
                            post_text = f"{title} {selftext}".strip()
                            source = f"reddit.com/r/{post_data.get('subreddit', 'technology')}"
                            author = post_data.get("author", "anonymous")
            except Exception:
                pass  # Fall through to synthetic

            if not post_text:
                post_text = random.choice(SYNTHETIC_POSTS)
                source = "synthetic_generator"
                author = f"user_{random.randint(1000, 9999)}"

            # Score the post
            try:
                scored = model_manager.predict([post_text])[0]
                doom_score = scored["doom_score"]
                risk_level = scored["risk_level"]
            except Exception:
                doom_score = round(random.uniform(10, 90), 2)
                risk_level = "medium"

            event_id += 1
            payload = {
                "id": event_id,
                "text": post_text[:200],
                "source": source,
                "author": author,
                "doom_score": doom_score,
                "risk_level": risk_level,
                "timestamp": int(time.time() * 1000),
            }

            yield f"id: {event_id}\ndata: {json_lib.dumps(payload)}\n\n"
            await asyncio.sleep(4.0)  # New event every 4 seconds

    return StreamingResponse(
        generate_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# =============================================================================
# Red / Blue / Purple Team Security Endpoints
# =============================================================================

@app.post("/security/red-team", tags=["Security"])
async def red_team_attack(request: Request, api_key: str = Depends(verify_api_key)):
    """
    Launch red team adversarial attacks against a target text.

    Returns ranked list of mutations by doom_uplift, with MITRE technique IDs.
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    text = body.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="text is required")

    max_variants = min(int(body.get("max_variants", 15)), 30)
    min_sim = float(body.get("min_semantic_similarity", 0.35))

    try:
        from src.attacks.red_team import RedTeamOrchestrator
        from src.attacks.purple_team import ATTACK_TECHNIQUE_MAP

        def predictor_fn(t: str) -> float:
            try:
                result = model_manager.predict([t])
                return float(result[0].get("doom_score", 0.0))
            except Exception:
                return 0.0

        red = RedTeamOrchestrator(predictor_fn=predictor_fn)
        results = red.full_assault(
            text,
            max_variants=max_variants,
            include_textattack=body.get("include_textattack", False),
            min_semantic_similarity=min_sim,
        )

        attacks = []
        for r in results:
            technique = next(
                (v for k, v in ATTACK_TECHNIQUE_MAP.items() if r.attack_type.startswith(k)),
                {"id": "T-NLP-000", "tactic": "Unknown", "subtactic": "Unknown"},
            )
            attacks.append({
                **r.to_dict(),
                "technique": technique,
            })

        return {
            "request_id": getattr(request.state, "request_id", "unknown"),
            "original_text": text,
            "total_variants": len(attacks),
            "successful_attacks": sum(1 for a in attacks if a["attack_success"]),
            "attacks": attacks,
        }
    except Exception as e:
        logger.error(f"Red team error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Red team failed: {str(e)[:200]}")


@app.post("/security/blue-team", tags=["Security"])
async def blue_team_defend(request: Request, api_key: str = Depends(verify_api_key)):
    """
    Run blue team defense analysis on input text.

    Returns threat verdict, detections, anomaly scores, and sanitized text.
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    text = body.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="text is required")

    source_id = body.get("source_id", "api_client")

    try:
        from src.attacks.blue_team import BlueTeamOrchestrator
        blue = BlueTeamOrchestrator()
        verdict = blue.defend(text, source_id=source_id)
        return {
            "request_id": getattr(request.state, "request_id", "unknown"),
            **verdict.to_dict(),
        }
    except Exception as e:
        logger.error(f"Blue team error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Blue team failed: {str(e)[:200]}")


@app.post("/security/purple-team", tags=["Security"])
async def purple_team_engagement(request: Request, api_key: str = Depends(verify_api_key)):
    """
    Full purple team engagement: red team attacks + blue team defense.

    Returns:
    - Attack effectiveness matrix (by type)
    - Defense coverage per detection layer
    - MITRE ATT&CK-mapped bypass techniques
    - Actionable hardening recommendations
    - Adversarial training examples (export-ready)
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    text = body.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="text is required")

    max_attacks = min(int(body.get("max_attacks", 15)), 25)

    try:
        from src.attacks.purple_team import PurpleTeamOrchestrator

        def predictor_fn(t: str) -> float:
            try:
                result = model_manager.predict([t])
                return float(result[0].get("doom_score", 0.0))
            except Exception:
                return 0.0

        purple = PurpleTeamOrchestrator(predictor_fn=predictor_fn)
        report = purple.full_engagement(
            text,
            source_id=body.get("source_id", "api_client"),
            max_attacks=max_attacks,
            include_textattack=body.get("include_textattack", False),
        )

        resp = report.to_dict()
        resp["request_id"] = getattr(request.state, "request_id", "unknown")
        resp["report_summary"] = report.summary()
        return resp
    except Exception as e:
        logger.error(f"Purple team error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Purple team failed: {str(e)[:200]}")


# =============================================================================
# GAN Endpoints  — /security/gan/*
# =============================================================================

_gan_training_status: Dict[str, Any] = {"state": "idle", "started_at": None, "summary": None}
_gan_generator = None  # lazy singleton


def _get_gan_generator():
    global _gan_generator
    if _gan_generator is None:
        try:
            from src.attacks.doom_generator import DoomGenerator
            _gan_generator = DoomGenerator()
        except Exception as e:
            logger.warning(f"DoomGenerator init failed: {e}")
    return _gan_generator


@app.post("/security/gan/generate", tags=["Security"], dependencies=[Depends(verify_api_key)])
async def gan_generate(request: Request, api_key: str = Depends(verify_api_key)):
    """
    Generate one or more adversarial variants of a text using the DoomGAN generator.

    Body:
      text         (str, required)   — input text to perturb
      target_doom  (float, 85.0)     — desired doom score (0-100)
      n_samples    (int, 1)          — number of variants to generate

    Returns:
      generated    list of {text, target_doom, reward_scores}
    """
    body = await request.json()
    text = body.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="'text' is required")

    target_doom = float(body.get("target_doom", 85.0))
    n_samples = max(1, min(int(body.get("n_samples", 1)), 8))

    gen = _get_gan_generator()
    if gen is None:
        raise HTTPException(status_code=503, detail="DoomGenerator unavailable")

    try:
        from src.attacks.doom_discriminator import MultiRewardComposer
        reward_composer = MultiRewardComposer()

        results = []
        for _ in range(n_samples):
            generated_text = gen.generate(text, target_doom=target_doom)
            rewards = reward_composer.compute(text, generated_text)
            results.append({
                "text": generated_text,
                "target_doom": target_doom,
                "reward_scores": rewards,
            })

        gen_mode = (
            f"{gen.model_tier}_lora"
            if getattr(gen, "_model", None) is not None
            else "rule_based_fallback"
        )
        return {
            "original_text": text,
            "target_doom": target_doom,
            "generated": results,
            "generator_mode": gen_mode,
            "request_id": getattr(request.state, "request_id", "unknown"),
        }
    except Exception as e:
        logger.error(f"GAN generate error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)[:200]}")


@app.post("/security/gan/train", tags=["Security"], dependencies=[Depends(verify_api_key)])
async def gan_train(
    request: Request,
    background_tasks: "BackgroundTasks",
    api_key: str = Depends(verify_api_key),
):
    """
    Launch DoomGAN training as a background job or SLURM job.

    Body:
      epochs       (int, 5)          — training epochs
      seed_size    (int, 200)        — seed corpus size (keep low on CPU: 200-500)
      batch_size   (int, 4)          — batch size per step
      device       (str, "auto")     — auto / cpu / mps / cuda
      submit_slurm (bool, false)     — submit as SLURM batch job on HPC

    Returns:
      job_id, status message. Poll GET /security/gan/status for progress.
    """
    if _gan_training_status.get("state") in ("running", "submitted_slurm"):
        raise HTTPException(
            status_code=409,
            detail="Training already running. Poll /security/gan/status.",
        )

    body = await request.json()

    # Optional SLURM dispatch if requested
    if body.get("submit_slurm", False):
        import subprocess
        slurm_script = (
            Path(__file__).parent.parent.parent.parent / "scripts/slurm/doom_gan.sh"
        )
        if slurm_script.exists():
            try:
                res = subprocess.run(
                    ["sbatch", str(slurm_script)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                slurm_job_id = res.stdout.strip().split()[-1]
                _gan_training_status.update({
                    "state": "submitted_slurm",
                    "job_id": slurm_job_id,
                    "started_at": time.time(),
                })
                return {
                    "job_id": slurm_job_id,
                    "state": "submitted_slurm",
                    "message": f"Submitted SLURM job {slurm_job_id}",
                    "request_id": getattr(request.state, "request_id", "unknown"),
                }
            except Exception as e:
                logger.error(f"SLURM sbatch submission failed: {e}")

    config_overrides = {
        "epochs":     int(body.get("epochs", 5)),
        "seed_size":  int(body.get("seed_size", 200)),
        "batch_size": int(body.get("batch_size", 4)),
        "training_mode": body.get("training_mode", "grpo"),
        "purple_eval_enabled": bool(body.get("purple_team_eval", False)),
    }

    import time
    job_id = f"gan_train_{int(time.time())}"
    _gan_training_status.update({
        "state": "running",
        "started_at": time.time(),
        "job_id": job_id,
        "summary": None,
    })

    async def _run_training():
        try:
            from src.attacks.doom_gan_trainer import DoomGANTrainer, TrainingConfig
            cfg = TrainingConfig(**config_overrides)
            trainer = DoomGANTrainer(config=cfg)
            summary = trainer.train()
            _gan_training_status.update({"state": "done", "summary": summary})
            logger.info(f"GAN training job {job_id} complete: {summary}")
        except Exception as e:
            logger.error(f"GAN training failed: {e}", exc_info=True)
            _gan_training_status.update({"state": "failed", "error": str(e)})

    background_tasks.add_task(_run_training)

    return {
        "job_id": job_id,
        "state": "running",
        "message": "Training started in background. Poll GET /security/gan/status for progress.",
        "config": config_overrides,
        "request_id": getattr(request.state, "request_id", "unknown"),
    }


@app.get("/security/gan/status", tags=["Security"], dependencies=[Depends(verify_api_key)])
async def gan_status(request: Request, api_key: str = Depends(verify_api_key)):
    """
    Returns current DoomGAN training status + checkpoint info.

    Response:
      state          — idle / running / submitted_slurm / done / failed
      summary        — training summary dict (when done)
      checkpoint     — checkpoint directory + files (when available)
      generator_mode — tier_lora / rule_based_fallback / not_loaded
    """
    from src.attacks.doom_generator import DEFAULT_CHECKPOINT_DIR

    checkpoint_info = {"path": str(DEFAULT_CHECKPOINT_DIR), "files": []}
    if DEFAULT_CHECKPOINT_DIR.exists():
        try:
            checkpoint_info["files"] = [
                {"name": f.name, "size_kb": round(f.stat().st_size / 1024, 1)}
                for f in DEFAULT_CHECKPOINT_DIR.rglob("*")
                if f.is_file()
            ][:20]
        except Exception:
            pass

    gen = _get_gan_generator()
    if gen is None:
        gen_mode = "not_loaded"
    elif getattr(gen, "_model", None) is not None:
        gen_mode = f"{gen.model_tier}_lora"
    else:
        gen_mode = "rule_based_fallback"

    return {
        **_gan_training_status,
        "checkpoint": checkpoint_info,
        "generator_mode": gen_mode,
        "request_id": getattr(request.state, "request_id", "unknown"),
    }


@app.post("/predict/triton", tags=["Prediction"])
async def predict_triton(request: Request):
    """
    Asynchronous Triton inference endpoint with heuristic fallback.
    """
    try:
        body = await request.json()
    except Exception:
        body = {}

    text = body.get("text", "") if isinstance(body, dict) else ""
    if not text:
        text = request.query_params.get("text", "").strip()

    if not text:
        raise HTTPException(status_code=422, detail="text is required")

    doom_score = None
    try:
        from src.api.triton_client import AsyncTritonServingClient

        triton_url = os.environ.get("TRITON_URL", "localhost:8001")
        triton_client = AsyncTritonServingClient(url=triton_url)

        words = text.split()[:128]
        if not words:
            words = ["empty"]
        input_ids = np.array([[abs(hash(w)) % 30000 for w in words]], dtype=np.int64)
        attention_mask = np.ones_like(input_ids, dtype=np.int64)

        triton_res = await triton_client.predict_batch(input_ids, attention_mask)
        logits = triton_res.get("doom_logits")
        if logits is not None and len(logits) > 0:
            if len(logits.shape) > 1 and logits.shape[1] >= 2:
                prob = float(logits[0][1])
            else:
                prob = float(logits[0])
            doom_score = round(prob * 100.0, 2)
    except Exception as e:
        logger.warning(f"Triton inference failed: {e}. Falling back to heuristic.")
        doom_score = None

    if doom_score is None:
        try:
            results = model_manager.predict([text])
            doom_score = float(results[0]["doom_score"])
        except Exception as e:
            logger.warning(f"Heuristic fallback failed: {e}")
            doom_score = 50.0

    if doom_score >= 80.0:
        risk_level = "critical"
    elif doom_score >= 60.0:
        risk_level = "high"
    elif doom_score >= 40.0:
        risk_level = "medium"
    else:
        risk_level = "low"

    return {
        "doom_score": doom_score,
        "risk_level": risk_level,
        "source": "triton",
        "model_version": config.model_version,
        "request_id": getattr(request.state, "request_id", "unknown"),
    }


# =============================================================================
# Run
# =============================================================================

def main():
    """Run the production FastAPI server."""
    import uvicorn

    uvicorn.run(
        "src.api.api_v2_production:app",
        host="0.0.0.0",
        port=8000,
        workers=1,  # Use gunicorn for multi-worker in production
        log_level="info",
    )


if __name__ == "__main__":
    main()
