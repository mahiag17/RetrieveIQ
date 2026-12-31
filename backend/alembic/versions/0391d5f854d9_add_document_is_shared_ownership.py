"""add_document_is_shared_ownership

Revision ID: 0391d5f854d9
Revises: c03b8e2d403b
Create Date: 2026-12-31 15:23:13.290090

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0391d5f854d9'
down_revision: Union[str, Sequence[str], None] = 'c03b8e2d403b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


_BENCHMARK_DOC_IDS_SQL = (
    "'attention_is_all_you_need', "
    "'bert', "
    "'gpt3', "
    "'rag', "
    "'sentence_bert', "
    "'dpr', "
    "'colbert', "
    "'lora', "
    "'resnet'"
)


def upgrade() -> None:
    """Upgrade schema with Document.is_shared and conservative benchmark backfill."""
    with op.batch_alter_table("documents", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "is_shared",
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            )
        )
        batch_op.create_check_constraint(
            op.f("ck_documents_shared_documents_have_no_owner"),
            "(NOT is_shared) OR user_id IS NULL",
        )
        batch_op.create_index(
            op.f("ix_documents_is_shared"),
            ["is_shared"],
            unique=False,
        )
        batch_op.create_index(
            "ix_documents_user_id_is_shared",
            ["user_id", "is_shared"],
            unique=False,
        )

    # Backfill is_shared=True ONLY for verified benchmark doc_ids whose stored
    # paths point inside data/papers/. Legacy private uploads with user_id IS NULL
    # remain private (is_shared=False).
    op.execute(
        sa.text(
            "UPDATE documents "
            "SET is_shared = TRUE "
            "WHERE user_id IS NULL "
            f"AND doc_id IN ({_BENCHMARK_DOC_IDS_SQL}) "
            "AND ("
            "REPLACE(file_path, '\\', '/') LIKE 'data/papers/%' "
            "OR REPLACE(file_path, '\\', '/') LIKE '%/data/papers/%'"
            ")"
        )
    )


def downgrade() -> None:
    """Downgrade schema by removing Stage 10.3 document ownership column and constraints."""
    with op.batch_alter_table("documents", schema=None) as batch_op:
        batch_op.drop_index("ix_documents_user_id_is_shared")
        batch_op.drop_index(op.f("ix_documents_is_shared"))
        batch_op.drop_constraint(
            op.f("ck_documents_shared_documents_have_no_owner"),
            type_="check",
        )
        batch_op.drop_column("is_shared")
