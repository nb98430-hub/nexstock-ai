#!/bin/sh
pip install -r requirements.txt && python -m uvicorn app:app --port 8000
