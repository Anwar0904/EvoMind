import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from backend.database.base import Base


class RegisteredModel(Base):
    __tablename__ = "registered_models"

    __table_args__ = (
        UniqueConstraint(
            "evolution_run_id",
            name="uq_registered_models_evolution_run_id",
        ),
        UniqueConstraint(
            "search_id",
            name="uq_registered_models_search_id",
        ),
        UniqueConstraint(
            "model_id",
            name="uq_registered_models_model_id",
        ),
        CheckConstraint(
            "char_length(pipeline_id) = 64",
            name="ck_registered_models_pipeline_id_length",
        ),
        CheckConstraint(
            "char_length(pipeline_sha256) = 64",
            name="ck_registered_models_pipeline_sha256_length",
        ),
        CheckConstraint(
            "char_length(model_manifest_sha256) = 64",
            name="ck_registered_models_manifest_sha256_length",
        ),
        CheckConstraint(
            "char_length(source_search_sha256) = 64",
            name="ck_registered_models_search_sha256_length",
        ),
        CheckConstraint(
            "char_length(source_final_sha256) = 64",
            name="ck_registered_models_final_sha256_length",
        ),
        CheckConstraint(
            "status IN ('registered', 'retired')",
            name="ck_registered_models_status",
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
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )

    evolution_run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "evolution_runs.id",
            ondelete="RESTRICT",
        ),
        nullable=False,
        index=True,
    )

    search_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        nullable=False,
        index=True,
    )

    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        nullable=False,
        index=True,
    )

    schema_version: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="1.0",
    )

    pipeline_id: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    pipeline_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    model_manifest_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    source_search_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    source_final_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    test_protocol_id: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    validation_metrics: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
    )

    final_test_metrics: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default="registered",
        index=True,
    )

    model_link_created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    final_evaluation_created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    retired_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
