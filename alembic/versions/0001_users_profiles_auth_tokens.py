"""Create M1 user, profile, and bearer-token tables."""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0001_users_profiles_auth_tokens"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("account_type", sa.String(length=16), nullable=False),
        sa.Column("username", sa.String(length=128), nullable=True),
        sa.Column("email", sa.String(length=320), nullable=True),
        sa.Column("password_hash", sa.String(length=512), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "account_type IN ('evaluation', 'normal')", name="ck_users_account_type"
        ),
        sa.CheckConstraint(
            "(account_type = 'evaluation' AND password_hash IS NULL) OR "
            "(account_type = 'normal' AND password_hash IS NOT NULL)",
            name="ck_users_password_matches_account_type",
        ),
        sa.CheckConstraint(
            "(account_type = 'evaluation' AND username IS NOT NULL) OR "
            "(account_type = 'normal' AND (username IS NOT NULL OR email IS NOT NULL))",
            name="ck_users_login_identity",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_users"),
    )
    op.create_index("uq_users_username", "users", ["username"], unique=True)
    op.create_index("uq_users_email", "users", ["email"], unique=True)

    op.create_table(
        "user_profiles",
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("address", sa.String(length=500), nullable=True),
        sa.Column("city", sa.String(length=128), nullable=False),
        sa.Column("diet", sa.String(length=16), nullable=False),
        sa.Column(
            "allergens",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("default_budget_rupees", sa.Integer(), nullable=True),
        sa.CheckConstraint(
            "diet IN ('veg', 'nonveg', 'jain', 'eggetarian')", name="ck_user_profiles_diet"
        ),
        sa.CheckConstraint("length(trim(city)) > 0", name="ck_user_profiles_city_nonempty"),
        sa.CheckConstraint(
            "jsonb_typeof(allergens) = 'array'", name="ck_user_profiles_allergens_array"
        ),
        sa.CheckConstraint(
            "default_budget_rupees IS NULL OR default_budget_rupees >= 0",
            name="ck_user_profiles_budget_nonnegative",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("user_id", name="pk_user_profiles"),
    )

    op.create_table(
        "auth_tokens",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("length(token_hash) = 64", name="ck_auth_tokens_hash_length"),
        sa.CheckConstraint("expires_at > created_at", name="ck_auth_tokens_expiry_after_create"),
        sa.CheckConstraint(
            "revoked_at IS NULL OR revoked_at >= created_at",
            name="ck_auth_tokens_revocation_after_create",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id", name="pk_auth_tokens"),
    )
    op.create_index("uq_auth_tokens_hash", "auth_tokens", ["token_hash"], unique=True)
    op.create_index("ix_auth_tokens_user_id", "auth_tokens", ["user_id"])
    op.create_index("ix_auth_tokens_expires_at", "auth_tokens", ["expires_at"])


def downgrade() -> None:
    op.drop_index("ix_auth_tokens_expires_at", table_name="auth_tokens")
    op.drop_index("ix_auth_tokens_user_id", table_name="auth_tokens")
    op.drop_index("uq_auth_tokens_hash", table_name="auth_tokens")
    op.drop_table("auth_tokens")
    op.drop_table("user_profiles")
    op.drop_index("uq_users_email", table_name="users")
    op.drop_index("uq_users_username", table_name="users")
    op.drop_table("users")
