import uuid
from datetime import datetime

from sqlalchemy import (
    DateTime,
    ForeignKey,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base


class DatasetMLConfiguration(Base):
    __tablename__ = "dataset_ml_configurations"

    __table_args__ = (
        UniqueConstraint(
            "dataset_version_id",
            name="uq_dataset_ml_configuration_version",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "projects.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    dataset_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "dataset_versions.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    schema_version: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="1.0",
    )

    task_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default="classification",
    )

    target_column: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    numeric_columns: Mapped[list] = mapped_column(
        JSONB,
        nullable=False,
    )

    categorical_columns: Mapped[list] = mapped_column(
        JSONB,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
