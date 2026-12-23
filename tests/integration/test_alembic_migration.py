"""PostgreSQL integration test for the initial Alembic migration."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url

from alembic import command

_APPLICATION_TABLES = {"users", "user_profiles", "auth_tokens"}
_EXPECTED_CONSTRAINTS = {
    "pk_users",
    "ck_users_account_type",
    "ck_users_password_matches_account_type",
    "ck_users_login_identity",
    "pk_user_profiles",
    "ck_user_profiles_diet",
    "ck_user_profiles_city_nonempty",
    "ck_user_profiles_allergens_array",
    "ck_user_profiles_budget_nonnegative",
    "user_profiles_user_id_fkey",
    "pk_auth_tokens",
    "ck_auth_tokens_hash_length",
    "ck_auth_tokens_expiry_after_create",
    "ck_auth_tokens_revocation_after_create",
    "auth_tokens_user_id_fkey",
}
_EXPECTED_INDEXES = {
    "uq_users_username",
    "uq_users_email",
    "uq_auth_tokens_hash",
    "ix_auth_tokens_user_id",
    "ix_auth_tokens_expires_at",
}


@pytest.fixture
def isolated_migration_database() -> Iterator[tuple[str, str]]:
    """Scope Alembic to a temporary schema in an explicitly named test database."""
    test_database_url = os.getenv("TEST_DATABASE_URL")
    if not test_database_url:
        pytest.skip("Set TEST_DATABASE_URL to a dedicated disposable PostgreSQL test database.")

    url = make_url(test_database_url)
    if (
        url.drivername != "postgresql+psycopg"
        or not url.database
        or not url.database.lower().startswith(("test_", "twiggy_test"))
    ):
        pytest.fail(
            "TEST_DATABASE_URL must use psycopg and name a dedicated test_ or twiggy_test database."
        )

    schema_name = f"twiggy_migration_test_{uuid4().hex}"
    schema_url = url.set(query={**url.query, "options": f"-csearch_path={schema_name}"})
    scoped_database_url = schema_url.render_as_string(hide_password=False)
    previous_database_url = os.environ.get("DATABASE_URL")
    admin_engine: Engine | None = None

    try:
        admin_engine = create_engine(test_database_url, pool_pre_ping=True, hide_parameters=True)
        with admin_engine.begin() as connection:
            connection.exec_driver_sql(f'CREATE SCHEMA "{schema_name}"')

        # Alembic's env.py reads DATABASE_URL. Set it from the validated test URL only,
        # with PostgreSQL search_path fixed to this test's unique schema.
        os.environ["DATABASE_URL"] = scoped_database_url
        yield schema_name, scoped_database_url
    finally:
        if previous_database_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = previous_database_url

        if admin_engine is not None:
            try:
                # schema_name is generated from a fixed prefix and UUID hex, so it is a
                # safe quoted PostgreSQL identifier and cannot target another schema.
                with admin_engine.begin() as connection:
                    connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE')
            finally:
                admin_engine.dispose()


def _catalog_state(engine: Engine, schema_name: str) -> tuple[set[str], set[str], set[str]]:
    """Read tables, constraints, and indexes directly from PostgreSQL catalogs."""
    with engine.connect() as connection:
        current_schema = connection.scalar(text("SELECT current_schema()"))
        assert current_schema == schema_name

        tables = set(
            connection.scalars(
                text(
                    "SELECT c.relname "
                    "FROM pg_class AS c "
                    "JOIN pg_namespace AS n ON n.oid = c.relnamespace "
                    "WHERE n.nspname = :schema_name AND c.relkind IN ('r', 'p')"
                ),
                {"schema_name": schema_name},
            )
        )
        application_tables = tables - {"alembic_version"}
        constraint_rows = connection.execute(
            text(
                "SELECT c.relname, con.conname "
                "FROM pg_constraint AS con "
                "JOIN pg_class AS c ON c.oid = con.conrelid "
                "JOIN pg_namespace AS n ON n.oid = c.relnamespace "
                "WHERE n.nspname = :schema_name"
            ),
            {"schema_name": schema_name},
        )
        constraints = {
            constraint_name
            for table_name, constraint_name in constraint_rows
            if table_name != "alembic_version"
        }
        index_rows = connection.execute(
            text("SELECT tablename, indexname FROM pg_indexes WHERE schemaname = :schema_name"),
            {"schema_name": schema_name},
        )
        indexes = {
            index_name for table_name, index_name in index_rows if table_name != "alembic_version"
        }
    return application_tables, constraints, indexes


def test_initial_migration_upgrades_and_downgrades_cleanly(
    isolated_migration_database: tuple[str, str],
) -> None:
    schema_name, scoped_database_url = isolated_migration_database
    project_root = Path(__file__).resolve().parents[2]
    alembic_config = Config(str(project_root / "alembic.ini"))
    alembic_config.set_main_option("script_location", str(project_root / "alembic"))
    inspection_engine = create_engine(scoped_database_url, pool_pre_ping=True, hide_parameters=True)

    try:
        command.upgrade(alembic_config, "0001_users_profiles_auth_tokens")

        tables, constraints, indexes = _catalog_state(inspection_engine, schema_name)
        assert tables == _APPLICATION_TABLES
        assert _EXPECTED_CONSTRAINTS <= constraints
        assert _EXPECTED_INDEXES <= indexes

        with inspection_engine.connect() as connection:
            revision = connection.scalar(text("SELECT version_num FROM alembic_version"))
        assert revision == "0001_users_profiles_auth_tokens"

        command.downgrade(alembic_config, "base")

        remaining_tables, remaining_constraints, remaining_indexes = _catalog_state(
            inspection_engine, schema_name
        )
        assert not remaining_tables
        assert not remaining_constraints
        assert not remaining_indexes
    finally:
        inspection_engine.dispose()
