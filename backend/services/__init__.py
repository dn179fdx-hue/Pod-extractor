"""Service layer for POD Extractor AI.

Phase 1 ships the contracts only. Each service module exposes a single
``run`` callable that later phases will implement (rembg / OpenCV / SAM).
"""
