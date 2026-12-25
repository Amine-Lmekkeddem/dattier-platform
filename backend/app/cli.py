"""python -m app.cli create-admin --username amine   (crée ou met à jour le mot de passe)"""
import argparse
import getpass

from app.database import Base, SessionLocal, engine
from app.models import Admin
from app.security import hash_password


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["create-admin"])
    ap.add_argument("--username", required=True)
    ap.add_argument("--password", help="sinon demandé de façon interactive")
    a = ap.parse_args()
    pw = a.password or getpass.getpass("Mot de passe : ")
    if len(pw) < 10:
        raise SystemExit("Mot de passe trop court (10 caractères minimum).")
    Base.metadata.create_all(engine)
    db = SessionLocal()
    adm = db.query(Admin).filter(Admin.username == a.username).first()
    if adm:
        adm.password_hash = hash_password(pw)
    else:
        db.add(Admin(username=a.username, password_hash=hash_password(pw)))
    db.commit()
    print("OK")


if __name__ == "__main__":
    main()
