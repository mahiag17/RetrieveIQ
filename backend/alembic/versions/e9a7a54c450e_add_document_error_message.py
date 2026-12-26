"""add_document_error_message

Revision ID: e9a7a54c450e
Revises: dd06047d6bae
Create Date: 2026-12-26 11:33:17.969974

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'e9a7a54c450e'
down_revision: Union[str, Sequence[str], None] = 'dd06047d6bae'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "documents",
        sa.Column("error_message", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("documents", "error_message")
