"""FastAPI application entry point for M1 authentication APIs."""

from fastapi import FastAPI

from twiggy_genie.api.routes.evaluation import router as evaluation_router

app = FastAPI(title="Twiggy Genie API")
app.include_router(evaluation_router)
