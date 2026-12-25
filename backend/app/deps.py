from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Admin
from app.security import decode_token

_bearer = HTTPBearer(auto_error=False)


def current_admin(creds: HTTPAuthorizationCredentials = Depends(_bearer), db: Session = Depends(get_db)) -> Admin:
    username = decode_token(creds.credentials) if creds else None
    admin = db.query(Admin).filter(Admin.username == username).first() if username else None
    if not admin:
        raise HTTPException(401, "Authentification requise.", headers={"WWW-Authenticate": "Bearer"})
    return admin
