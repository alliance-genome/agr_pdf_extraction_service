"""Add isolated pdfx_v2_job table for PDFX v2 PostgreSQL queue & cross-instance coordination.

Coexists safely with v1 `pipeline_job` without modifying or querying v1 rows.
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "a1b2c3d4e5f6"
down_revision = "f6a7b8c9d0e1"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "pdfx_v2_job",
        sa.Column(
            "process_id",
            postgresql.UUID(as_uuid=False),
            sa.ForeignKey("extraction_run.process_id"),
            primary_key=True,
        ),
        sa.Column("state", sa.String(), nullable=False, server_default="queued"),
        sa.Column("generation", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("claimed_by", sa.String(), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("deadline_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("cancel_reason", sa.Text(), nullable=True),
        sa.Column("upload_s3_key", sa.String(), nullable=False),
        sa.Column(
            "options_json",
            sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
            nullable=False,
        ),
        sa.Column(
            "progress_json",
            sa.JSON().with_variant(postgresql.JSONB, "postgresql"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
        if_not_exists=True,
    )

    op.create_index(
        "idx_pdfx_v2_job_claim",
        "pdfx_v2_job",
        ["state", "created_at"],
        postgresql_where=sa.text("state IN ('queued', 'running')"),
        if_not_exists=True,
    )

    # Grant least-privilege DML on the new table to the runtime app role when present.
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            """
            DO $$
            BEGIN
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'pdfx_app') THEN
                    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE pdfx_v2_job TO pdfx_app;
                END IF;
            END
            $$;
            """
        )


def downgrade():
    op.drop_index("idx_pdfx_v2_job_claim", table_name="pdfx_v2_job")
    op.drop_table("pdfx_v2_job")
