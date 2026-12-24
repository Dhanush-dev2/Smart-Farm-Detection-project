"""CLI launcher for the free SFIDS backend service.

Usage:
    python run_backend.py
    python run_backend.py --host 127.0.0.1 --port 8000 --reload
"""
from __future__ import annotations

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the free SFIDS backend API server.")
    parser.add_argument(
        "--host",
        default=os.getenv("SFIDS_HOST", "0.0.0.0"),
        help="Host interface to bind (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT") or os.getenv("SFIDS_PORT") or "8000"),
        help="Port to listen on (default: 8000).",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for local development.",
    )
    args = parser.parse_args()

    print(f"Starting SFIDS Backend API on http://{args.host}:{args.port}")
    print(f"  Docs:      http://localhost:{args.port}/docs")
    print(f"  OpenAPI:   http://localhost:{args.port}/openapi.json")
    print(f"  Health:    http://localhost:{args.port}/api/health")
    print(f"  WebSocket: ws://localhost:{args.port}/ws/events")
    uvicorn.run(
        "backend.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
