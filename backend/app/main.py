import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import config as C
from app.database import Base, SessionLocal, engine as db_engine
from app.models import Admin
from app.routers import admin, public
from app.security import hash_password
from app.services import engine, model_registry, retraining

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(db_engine)
    db = SessionLocal()
    try:
        if C.ADMIN_USERNAME and C.ADMIN_PASSWORD and db.query(Admin).count() == 0:
            db.add(Admin(username=C.ADMIN_USERNAME, password_hash=hash_password(C.ADMIN_PASSWORD)))
            db.commit()
            log.info("Administrateur '%s' créé.", C.ADMIN_USERNAME)
        elif db.query(Admin).count() == 0:
            log.warning("Aucun administrateur : définir ADMIN_USERNAME/ADMIN_PASSWORD ou lancer  python -m app.cli create-admin")
        retraining.mark_interrupted(db)
        model_registry.ensure_initial_version(db)
    finally:
        db.close()
    engine.load_engine()          # modèle chargé UNE fois au démarrage
    yield


app = FastAPI(title="Dattier — Plateforme de diagnostic", lifespan=lifespan)
app.include_router(public.router, prefix="/api")
app.include_router(admin.router, prefix="/api/admin")

app.mount("/media/uploads", StaticFiles(directory=C.UPLOADS_DIR), name="uploads")
app.mount("/media/gradcam", StaticFiles(directory=C.GRADCAM_DIR), name="gradcam")
app.mount("/admin", StaticFiles(directory=C.FRONTEND_DIR / "admin", html=True), name="admin-ui")
app.mount("/", StaticFiles(directory=C.FRONTEND_DIR, html=True), name="public-ui")
