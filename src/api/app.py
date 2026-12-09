"""RetainRight FastAPI scoring service (Sprint 4, RR-14). Placeholder health endpoint."""
try:
    from fastapi import FastAPI
    app = FastAPI(title="RetainRight Scoring API", version="0.2.0")

    @app.get("/health")
    def health():
        return {"status": "ok"}
except ImportError:  # FastAPI not installed in lightweight CI
    app = None
