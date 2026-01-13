
# logger.py
import logging

def get_logger(name: str = "midline"):
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s"
    )
    return logging.getLogger(name)
