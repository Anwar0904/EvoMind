from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.security import DUMMY_PASSWORD_HASH, hash_password, verify_password
from backend.models.user import User


def normalize_email(email: str) -> str:
    return email.strip().casefold()


def get_user_by_email(
    db: Session,
    email: str,
) -> User | None:
    normalized_email = normalize_email(email)

    statement = select(User).where(
        User.email == normalized_email
    )

    return db.scalar(statement)


def create_user(
    db: Session,
    *,
    email: str,
    password: str,
) -> User:
    user = User(
        email=normalize_email(email),
        password_hash=hash_password(password),
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return user


def authenticate_user(
    db: Session,
    *,
    email: str,
    password: str,
) -> User | None:
    user = get_user_by_email(db, email)

    if user is None:
        verify_password(password, DUMMY_PASSWORD_HASH)
        return None

    if not verify_password(
        password,
        user.password_hash,
    ):
        return None

    return user
