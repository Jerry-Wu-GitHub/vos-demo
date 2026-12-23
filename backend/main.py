"""Backend startup entry point."""
import logging

import uvicorn

from app import app
from app.config import get_settings


def main() -> None:
    """Configure logging and start the Uvicorn server."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = get_settings()
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")


if __name__ == "__main__":
    main()
