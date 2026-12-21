import logging

import uvicorn

from app import app
from app.config import get_settings


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = get_settings()
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")
