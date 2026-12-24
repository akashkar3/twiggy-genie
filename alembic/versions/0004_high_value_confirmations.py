"""Add high-value order confirmation state."""

from alembic import op
import sqlalchemy as sa

revision: str = "0004_high_value_confirmations"
down_revision: str | None = "0003_order_confirmations"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "order_confirmations",
        sa.Column("high_value_confirmed_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("order_confirmations", "high_value_confirmed_at")
