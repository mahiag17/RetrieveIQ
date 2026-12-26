"""add_citation_number

Revision ID: 947a2d2f94f7
Revises: e9a7a54c450e
Create Date: 2026-12-26 12:11:04.310368

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '947a2d2f94f7'
down_revision: Union[str, Sequence[str], None] = 'e9a7a54c450e'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table("citations", schema=None) as batch_op:
        batch_op.add_column(sa.Column("citation_number", sa.Integer(), nullable=True))
        batch_op.create_check_constraint(
            op.f("ck_citations_citation_number_positive"),
            "citation_number IS NULL OR citation_number >= 1",
        )
    op.create_index(
        "uq_citations_message_id_citation_number",
        "citations",
        ["message_id", "citation_number"],
        unique=True,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("uq_citations_message_id_citation_number", table_name="citations")
    with op.batch_alter_table("citations", schema=None) as batch_op:
        batch_op.drop_constraint(
            op.f("ck_citations_citation_number_positive"),
            type_="check",
        )
        batch_op.drop_column("citation_number")
