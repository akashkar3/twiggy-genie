"""PostgreSQL migration test for persistent commerce tables."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError

from alembic import command

_M1_TABLES = {"users", "user_profiles", "auth_tokens"}
_COMMERCE_TABLES = {"carts", "cart_items", "orders", "order_items"}
_CONFIRMATION_TABLES = {"order_confirmations"}
_CONFIRMATION_COLUMNS = {
    "id",
    "user_id",
    "cart_id",
    "restaurant_id",
    "cart_fingerprint",
    "total_rupees",
    "created_at",
    "expires_at",
    "used_at",
    "high_value_confirmed_at",
}
_COMMERCE_CONSTRAINTS = {
    "pk_carts",
    "ck_carts_status",
    "ck_carts_restaurant_id_nonempty",
    "carts_user_id_fkey",
    "pk_cart_items",
    "ck_cart_items_quantity_positive",
    "ck_cart_items_dish_id_nonempty",
    "uq_cart_items_cart_dish",
    "cart_items_cart_id_fkey",
    "pk_orders",
    "ck_orders_status",
    "ck_orders_total_nonnegative",
    "ck_orders_delivery_address_nonempty",
    "ck_orders_restaurant_id_nonempty",
    "orders_user_id_fkey",
    "pk_order_items",
    "ck_order_items_quantity_positive",
    "ck_order_items_price_nonnegative",
    "ck_order_items_dish_id_nonempty",
    "ck_order_items_name_nonempty",
    "uq_order_items_order_dish",
    "order_items_order_id_fkey",
}
_CONFIRMATION_CONSTRAINTS = {
    "pk_order_confirmations",
    "ck_order_confirmations_total_nonnegative",
    "order_confirmations_user_id_fkey",
    "order_confirmations_cart_id_fkey",
}
_COMMERCE_INDEXES = {
    "uq_carts_one_active_per_user",
    "ix_carts_user_created_at",
    "ix_orders_user_created_at",
    "ix_orders_status_created_at",
    "ix_orders_restaurant_id",
}
_CONFIRMATION_INDEXES = {
    "ix_order_confirmations_user_expires",
    "ix_order_confirmations_cart_id",
}


@pytest.fixture
def isolated_commerce_database() -> Iterator[tuple[str, str]]:
    """Use only a uniquely named schema in an explicitly named test database."""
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

    schema_name = f"twiggy_commerce_test_{uuid4().hex}"
    schema_url = url.set(query={**url.query, "options": f"-csearch_path={schema_name}"})
    scoped_database_url = schema_url.render_as_string(hide_password=False)
    previous_database_url = os.environ.get("DATABASE_URL")
    admin_engine: Engine | None = None

    try:
        admin_engine = create_engine(test_database_url, pool_pre_ping=True, hide_parameters=True)
        with admin_engine.begin() as connection:
            connection.exec_driver_sql(f'CREATE SCHEMA "{schema_name}"')

        # Alembic reads DATABASE_URL; point it only at the validated test database
        # and this test's unique schema.
        os.environ["DATABASE_URL"] = scoped_database_url
        yield schema_name, scoped_database_url
    finally:
        if previous_database_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = previous_database_url

        if admin_engine is not None:
            try:
                # The generated prefix and UUID hex are safe inside this quoted identifier.
                with admin_engine.begin() as connection:
                    connection.exec_driver_sql(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE')
            finally:
                admin_engine.dispose()


def _schema_catalog(engine: Engine, schema_name: str) -> tuple[set[str], set[str], set[str]]:
    """Return table names, constraint names, and index names from PostgreSQL catalogs."""
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT current_schema()")) == schema_name

        tables = set(
            connection.scalars(
                text(
                    "SELECT c.relname FROM pg_class AS c "
                    "JOIN pg_namespace AS n ON n.oid = c.relnamespace "
                    "WHERE n.nspname = :schema_name AND c.relkind IN ('r', 'p')"
                ),
                {"schema_name": schema_name},
            )
        )
        constraints = set(
            connection.scalars(
                text(
                    "SELECT con.conname FROM pg_constraint AS con "
                    "JOIN pg_class AS c ON c.oid = con.conrelid "
                    "JOIN pg_namespace AS n ON n.oid = c.relnamespace "
                    "WHERE n.nspname = :schema_name"
                ),
                {"schema_name": schema_name},
            )
        )
        indexes = set(
            connection.scalars(
                text("SELECT indexname FROM pg_indexes WHERE schemaname = :schema_name"),
                {"schema_name": schema_name},
            )
        )
    return tables, constraints, indexes


def _assert_one_active_cart_per_user(engine: Engine) -> None:
    """Verify the partial index blocks only duplicate active carts."""
    user_id = uuid4()
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO users (id, account_type, username, email, password_hash) "
                "VALUES (:user_id, 'evaluation', :username, NULL, NULL)"
            ),
            {"user_id": user_id, "username": f"commerce_index_test_{user_id.hex}"},
        )
        connection.execute(
            text("INSERT INTO carts (id, user_id, status) VALUES (:cart_id, :user_id, 'active')"),
            {"cart_id": uuid4(), "user_id": user_id},
        )

    with pytest.raises(IntegrityError), engine.begin() as connection:
        connection.execute(
            text("INSERT INTO carts (id, user_id, status) VALUES (:cart_id, :user_id, 'active')"),
            {"cart_id": uuid4(), "user_id": user_id},
        )

    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO carts (id, user_id, status) VALUES (:cart_id, :user_id, 'checked_out')"
            ),
            {"cart_id": uuid4(), "user_id": user_id},
        )


def _expect_integrity_error(engine: Engine, statement: str, parameters: dict[str, object]) -> None:
    """Run one invalid insert in its own transaction and roll it back."""
    with pytest.raises(IntegrityError), engine.begin() as connection:
        connection.execute(text(statement), parameters)


def _assert_commerce_checks_reject_invalid_rows(engine: Engine) -> None:
    """Verify required positive, nonnegative, unique, and status constraints."""
    user_id = uuid4()
    cart_id = uuid4()
    order_id = uuid4()
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO users (id, account_type, username, email, password_hash) "
                "VALUES (:user_id, 'evaluation', :username, NULL, NULL)"
            ),
            {"user_id": user_id, "username": f"commerce_checks_test_{user_id.hex}"},
        )
        connection.execute(
            text("INSERT INTO carts (id, user_id, status) VALUES (:id, :user_id, 'active')"),
            {"id": cart_id, "user_id": user_id},
        )
        connection.execute(
            text(
                "INSERT INTO cart_items (id, cart_id, dish_id, quantity) "
                "VALUES (:id, :cart_id, 'D-CHECK-UNIQUE', 1)"
            ),
            {"id": uuid4(), "cart_id": cart_id},
        )
        connection.execute(
            text(
                "INSERT INTO orders "
                "(id, user_id, restaurant_id, status, total_rupees, delivery_address) "
                "VALUES (:id, :user_id, 'R-CHECK', 'PLACED', 10, 'Test address')"
            ),
            {"id": order_id, "user_id": user_id},
        )

    _expect_integrity_error(
        engine,
        "INSERT INTO cart_items (id, cart_id, dish_id, quantity) "
        "VALUES (:id, :cart_id, 'D-CHECK-ZERO', 0)",
        {"id": uuid4(), "cart_id": cart_id},
    )
    _expect_integrity_error(
        engine,
        "INSERT INTO cart_items (id, cart_id, dish_id, quantity) "
        "VALUES (:id, :cart_id, 'D-CHECK-UNIQUE', 2)",
        {"id": uuid4(), "cart_id": cart_id},
    )
    _expect_integrity_error(
        engine,
        "INSERT INTO order_items (id, order_id, dish_id, dish_name, quantity, unit_price_rupees) "
        "VALUES (:id, :order_id, 'D-CHECK-ZERO', 'Test dish', 0, 10)",
        {"id": uuid4(), "order_id": order_id},
    )
    _expect_integrity_error(
        engine,
        "INSERT INTO orders "
        "(id, user_id, restaurant_id, status, total_rupees, delivery_address) "
        "VALUES (:id, :user_id, 'R-CHECK', 'PLACED', -1, 'Test address')",
        {"id": uuid4(), "user_id": user_id},
    )
    _expect_integrity_error(
        engine,
        "INSERT INTO order_items (id, order_id, dish_id, dish_name, quantity, unit_price_rupees) "
        "VALUES (:id, :order_id, 'D-CHECK-NEGATIVE', 'Test dish', 1, -1)",
        {"id": uuid4(), "order_id": order_id},
    )
    _expect_integrity_error(
        engine,
        "INSERT INTO orders "
        "(id, user_id, restaurant_id, status, total_rupees, delivery_address) "
        "VALUES (:id, :user_id, 'R-CHECK', 'INVALID', 10, 'Test address')",
        {"id": uuid4(), "user_id": user_id},
    )


def test_commerce_migration_upgrades_and_downgrades(
    isolated_commerce_database: tuple[str, str],
) -> None:
    schema_name, scoped_database_url = isolated_commerce_database
    project_root = Path(__file__).resolve().parents[2]
    alembic_config = Config(str(project_root / "alembic.ini"))
    alembic_config.set_main_option("script_location", str(project_root / "alembic"))
    inspection_engine = create_engine(scoped_database_url, pool_pre_ping=True, hide_parameters=True)

    try:
        command.upgrade(alembic_config, "head")

        tables, constraints, indexes = _schema_catalog(inspection_engine, schema_name)
        assert tables == (
            _M1_TABLES | _COMMERCE_TABLES | _CONFIRMATION_TABLES | {"alembic_version"}
        )
        assert _COMMERCE_CONSTRAINTS <= constraints
        assert _CONFIRMATION_CONSTRAINTS <= constraints
        assert _COMMERCE_INDEXES <= indexes
        assert _CONFIRMATION_INDEXES <= indexes
        # Unique constraints create backing indexes in PostgreSQL.
        assert {"uq_cart_items_cart_dish", "uq_order_items_order_dish"} <= indexes

        with inspection_engine.connect() as connection:
            confirmation_columns = set(
                connection.scalars(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = :schema_name "
                        "AND table_name = 'order_confirmations'"
                    ),
                    {"schema_name": schema_name},
                )
            )
        assert confirmation_columns == _CONFIRMATION_COLUMNS

        _assert_one_active_cart_per_user(inspection_engine)
        _assert_commerce_checks_reject_invalid_rows(inspection_engine)

        with inspection_engine.connect() as connection:
            partial_predicate = connection.scalar(
                text(
                    "SELECT pg_get_expr(index_data.indpred, index_data.indrelid) "
                    "FROM pg_index AS index_data "
                    "JOIN pg_class AS index_class ON index_class.oid = index_data.indexrelid "
                    "JOIN pg_namespace AS namespace ON namespace.oid = index_class.relnamespace "
                    "WHERE namespace.nspname = :schema_name "
                    "AND index_class.relname = 'uq_carts_one_active_per_user'"
                ),
                {"schema_name": schema_name},
            )
        assert partial_predicate is not None
        assert "status" in partial_predicate and "active" in partial_predicate

        with inspection_engine.connect() as connection:
            revision = connection.scalar(text("SELECT version_num FROM alembic_version"))
        assert revision == "0004_high_value_confirmations"

        command.downgrade(alembic_config, "0002_commerce")

        m2_tables, m2_constraints, m2_indexes = _schema_catalog(inspection_engine, schema_name)
        assert m2_tables == _M1_TABLES | _COMMERCE_TABLES | {"alembic_version"}
        assert not (_CONFIRMATION_CONSTRAINTS & m2_constraints)
        assert not (_CONFIRMATION_INDEXES & m2_indexes)

        with inspection_engine.connect() as connection:
            revision = connection.scalar(text("SELECT version_num FROM alembic_version"))
        assert revision == "0002_commerce"

        command.downgrade(alembic_config, "0001_users_profiles_auth_tokens")

        remaining_tables, remaining_constraints, remaining_indexes = _schema_catalog(
            inspection_engine, schema_name
        )
        assert remaining_tables == _M1_TABLES | {"alembic_version"}
        assert not (_COMMERCE_CONSTRAINTS & remaining_constraints)
        assert not (_CONFIRMATION_CONSTRAINTS & remaining_constraints)
        assert not (_COMMERCE_INDEXES & remaining_indexes)
        assert not (_CONFIRMATION_INDEXES & remaining_indexes)
        assert not ({"uq_cart_items_cart_dish", "uq_order_items_order_dish"} & remaining_indexes)

        with inspection_engine.connect() as connection:
            revision = connection.scalar(text("SELECT version_num FROM alembic_version"))
        assert revision == "0001_users_profiles_auth_tokens"
    finally:
        inspection_engine.dispose()
