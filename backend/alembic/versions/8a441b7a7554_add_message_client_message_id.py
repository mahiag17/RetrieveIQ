"""add_message_client_message_id

Revision ID: 8a441b7a7554
Revises: 947a2d2f94f7
Create Date: 2026-12-30 17:29:27.757793

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '8a441b7a7554'
down_revision: Union[str, Sequence[str], None] = '947a2d2f94f7'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table("messages", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("client_message_id", sa.String(length=128), nullable=True)
        )
    op.create_index(
        "uq_messages_conversation_id_client_message_id",
        "messages",
        ["conversation_id", "client_message_id"],
        unique=True,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        "uq_messages_conversation_id_client_message_id",
        table_name="messages",
    )
    with op.batch_alter_table("messages", schema=None) as batch_op:
        batch_op.drop_column("client_message_id")
