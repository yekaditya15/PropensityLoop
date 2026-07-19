from fastapi import APIRouter

router = APIRouter(prefix="/analysis", tags=["analysis"])

# Reserved for cross-experiment analysis endpoints in the full study.
# No pilot-scope routes live here yet — per-experiment results are served
# under /experiments/{id}/results/* in routes_experiments.py.
