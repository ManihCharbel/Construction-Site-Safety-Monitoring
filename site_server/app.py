"""Hub API. Event endpoints are added in S0-4b; this is the health check only."""

from fastapi import FastAPI

app = FastAPI(title="Site Safety Hub")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
