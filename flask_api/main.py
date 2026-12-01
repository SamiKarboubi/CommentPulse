"""Entry point.

Production (Docker):  gunicorn "flask_api.main:app"
Local development:    python -m flask_api.main
"""

import logging
import os

from flask_api.app import create_app

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

app = create_app()

if __name__ == "__main__":
    # The Werkzeug debugger allows arbitrary code execution, so it is never
    # enabled here, and the dev server only listens on localhost by default.
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=False,
    )
