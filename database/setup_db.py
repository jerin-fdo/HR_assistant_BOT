"""
Database setup script. Run once before first ingestion.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from database.db_engine import init_db
from loguru import logger

if __name__ == "__main__":
    logger.info("Initializing HR Assistant database...")
    init_db()
    logger.info("Done. Tables are ready.")
