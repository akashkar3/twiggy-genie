"""Offline metadata tests for persistent commerce models."""

from uuid import UUID

from sqlalchemy import CheckConstraint, UniqueConstraint, inspect

from twiggy_genie.db.base import Base
from twiggy_genie.db.commerce_models import Cart, CartItem, Order, OrderItem


def _constraint_names(model: type[Base]) -> set[str]:
    return {
        constraint.name
        for constraint in model.__table__.constraints
        if isinstance(constraint, (CheckConstraint, UniqueConstraint)) and constraint.name
    }


def test_commerce_models_have_expected_primary_and_foreign_keys() -> None:
    commerce_tables = {
        Cart.__table__.name,
        CartItem.__table__.name,
        Order.__table__.name,
        OrderItem.__table__.name,
    }
    assert commerce_tables <= set(Base.metadata.tables)
    for model in (Cart, CartItem, Order, OrderItem):
        assert model.__table__.c.id.type.python_type is UUID
    assert {
        foreign_key.target_fullname for foreign_key in Cart.__table__.c.user_id.foreign_keys
    } == {"users.id"}
    assert {
        foreign_key.target_fullname for foreign_key in CartItem.__table__.c.cart_id.foreign_keys
    } == {"carts.id"}
    assert {
        foreign_key.target_fullname for foreign_key in Order.__table__.c.user_id.foreign_keys
    } == {"users.id"}
    assert {
        foreign_key.target_fullname for foreign_key in OrderItem.__table__.c.order_id.foreign_keys
    } == {"orders.id"}


def test_active_cart_index_is_unique_and_partial() -> None:
    index = next(
        index for index in Cart.__table__.indexes if index.name == "uq_carts_one_active_per_user"
    )

    assert index.unique is True
    assert str(index.dialect_options["postgresql"]["where"]) == "status = 'active'"


def test_commerce_models_define_quantity_price_status_and_snapshot_constraints() -> None:
    assert "ck_carts_status" in _constraint_names(Cart)
    assert "ck_cart_items_quantity_positive" in _constraint_names(CartItem)
    assert "uq_cart_items_cart_dish" in _constraint_names(CartItem)
    assert "ck_orders_status" in _constraint_names(Order)
    status_constraint = next(
        constraint
        for constraint in Order.__table__.constraints
        if constraint.name == "ck_orders_status"
    )
    assert "PLACED" in str(status_constraint.sqltext)
    assert "ck_orders_total_nonnegative" in _constraint_names(Order)
    assert "ck_orders_delivery_address_nonempty" in _constraint_names(Order)
    assert "ck_order_items_quantity_positive" in _constraint_names(OrderItem)
    assert "ck_order_items_price_nonnegative" in _constraint_names(OrderItem)
    assert "uq_order_items_order_dish" in _constraint_names(OrderItem)


def test_commerce_models_have_relationships_and_timezone_aware_timestamps() -> None:
    assert inspect(Cart).relationships["user"].mapper.class_.__name__ == "User"
    assert inspect(Cart).relationships["items"].mapper.class_ is CartItem
    assert inspect(CartItem).relationships["cart"].mapper.class_ is Cart
    assert inspect(Order).relationships["user"].mapper.class_.__name__ == "User"
    assert inspect(Order).relationships["items"].mapper.class_ is OrderItem
    assert inspect(OrderItem).relationships["order"].mapper.class_ is Order

    for model in (Cart, Order):
        assert model.__table__.c.created_at.type.timezone is True
        assert model.__table__.c.updated_at.type.timezone is True
