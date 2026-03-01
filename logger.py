import logging
from logging.handlers import RotatingFileHandler
import os

BASE_DIR = os.environ.get("BASE_DIR", "")
if BASE_DIR:
    os.makedirs(BASE_DIR, exist_ok=True)

# Configure Rotating Log Handler to be shared across the framework
log_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler = RotatingFileHandler(os.path.join(BASE_DIR, 'app.log') if BASE_DIR else 'app.log', maxBytes=10*1024*1024, backupCount=1)
file_handler.setFormatter(log_formatter)

console_handler = logging.StreamHandler()
console_handler.setFormatter(log_formatter)

def get_logger(module_name: str) -> logging.Logger:
    logger = logging.getLogger(module_name)
    logger.setLevel(logging.INFO)
    
    # Avoid adding handlers multiple times if instantiated multiple places
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
    
    return logger
