
import logging
import os


def setup_logging(script_name):
    try:
        logger = logging.getLogger(script_name)
        logger.setLevel(logging.DEBUG)

        if not logger.handlers:
            log_folder = "logs"
            os.makedirs(log_folder, exist_ok=True)

            log_file = os.path.join(
                log_folder,
                f"{script_name}.log"
            )

            handler = logging.FileHandler(
                log_file,
                mode="w"
            )

            formatter = logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s'
            )

            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.propagate = False

        return logger

    except Exception as e:
        print(f"Logging setup error: {e}")
        raise
