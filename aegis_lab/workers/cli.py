"""
Standalone Worker Daemon CLI for Aegis Research Lab.

Usage:
    python -m aegis_lab.workers.cli --concurrency 4
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
from pathlib import Path

from aegis_lab.storage.database import DatabaseManager
from aegis_lab.storage.parquet_store import ParquetAnalyticsStore
from aegis_lab.telemetry import TELEMETRY
from aegis_lab.workers.runner import WorkerPool


async def run_worker_daemon(*, concurrency: int, database_url: str | None, artifacts_dir: Path | None, once: bool) -> None:
    db_mgr = DatabaseManager(database_url)
    db_mgr.init_schema()
    store = ParquetAnalyticsStore(artifacts_dir)
    pool = WorkerPool(db_mgr, store, concurrency=concurrency)

    if once:
        processed = await pool.process_once()
        TELEMETRY.logger.info("Worker processed once", extra={"run_id": processed})
        return

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    pool.start()
    TELEMETRY.logger.info(
        "Aegis standalone worker daemon started",
        extra={"worker_id": pool.worker_id, "concurrency": concurrency},
    )
    try:
        while not stop_event.is_set():
            await asyncio.sleep(0.5)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await pool.stop()
        TELEMETRY.logger.info("Aegis standalone worker daemon stopped")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aegis Research Lab Worker Daemon")
    parser.add_argument("--concurrency", type=int, default=int(os.getenv("AEGIS_WORKER_CONCURRENCY", "4")))
    parser.add_argument("--database-url", type=str, default=os.getenv("DATABASE_URL"))
    parser.add_argument("--artifacts-dir", type=str, default=os.getenv("AEGIS_ARTIFACTS_DIR"))
    parser.add_argument("--once", action="store_true", help="Process at most one queued run and exit")
    args = parser.parse_args()

    art_dir = Path(args.artifacts_dir) if args.artifacts_dir else None
    asyncio.run(
        run_worker_daemon(
            concurrency=args.concurrency,
            database_url=args.database_url,
            artifacts_dir=art_dir,
            once=args.once,
        )
    )


if __name__ == "__main__":
    main()
