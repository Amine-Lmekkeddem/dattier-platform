
"""Point d'entrée du sous-processus :
python -m app.training.job <cycle_id>
"""
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s"
)

logger = logging.getLogger("training.job")


def main():
    if len(sys.argv) != 2:
        logger.error("Usage: python -m app.training.job <cycle_id>")
        sys.exit(2)

    try:
        cycle_id = int(sys.argv[1])
        if cycle_id <= 0:
            raise ValueError("cycle_id doit être positif")
    except ValueError:
        logger.error("Identifiant de cycle invalide : %s", sys.argv[1])
        sys.exit(2)

    from app.training.pipeline import run_cycle

    try:
        run_cycle(cycle_id)
    except Exception:
        logger.exception("Échec technique du cycle %s", cycle_id)
        sys.exit(1)


if __name__ == "__main__":
    main()
