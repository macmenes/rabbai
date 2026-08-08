"""RabbAI — a self-hosted AI chavruta.

Rebuilt on NeuralWatt (energy-priced, OpenAI-compatible) with a two-tier
GLM-5.2 router.
"""

from __future__ import annotations

from pathlib import Path

from flask import Flask, Response, send_from_directory

from .config import config

__version__ = "2.0.0"

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app() -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["JSON_SORT_KEYS"] = False

    from .api import api  # imported here so config/env is settled first

    app.register_blueprint(api)

    @app.get("/")
    def index() -> Response:
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/manifest.webmanifest")
    def manifest() -> Response:
        return send_from_directory(
            STATIC_DIR, "manifest.webmanifest", mimetype="application/manifest+json"
        )

    @app.get("/sw.js")
    def service_worker() -> Response:
        # Served from the root so its scope covers the whole app.
        response = send_from_directory(STATIC_DIR, "sw.js", mimetype="application/javascript")
        response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/static/<path:filename>")
    def static_files(filename: str) -> Response:
        return send_from_directory(STATIC_DIR, filename)

    return app


def main() -> None:
    problems = config.validate()
    if problems:
        print("RabbAI configuration warnings:")
        for problem in problems:
            print(f"  - {problem}")
        print()

    app = create_app()
    print(f"RabbAI {__version__}")
    print(f"  provider : {config.base_url}")
    print(f"  deep     : {config.model_deep}")
    print(f"  ops      : {config.model_ops}")
    print(f"  db       : {config.db_path}")
    print(f"  vault    : {config.vault_path or 'not configured'}")
    print(f"  serving  : http://{config.host}:{config.port}")
    app.run(host=config.host, port=config.port, debug=config.debug, threaded=True)


if __name__ == "__main__":
    main()
