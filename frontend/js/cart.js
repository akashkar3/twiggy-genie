/**
 * Authenticated persistent cart helpers.
 * Bodies match CartItemCreate / CartItemQuantityUpdate (dish_id + quantity only).
 */

import { apiRequest } from "./api.js";
import { getStoredToken } from "./auth.js";

function requireToken() {
  const token = getStoredToken();
  if (!token) {
    throw new Error("Start an evaluation session before using the cart.");
  }
  return token;
}

/** POST /api/cart — create or return the active cart. */
export function createOrGetCart() {
  return apiRequest("/api/cart", { method: "POST", token: requireToken() });
}

/** GET /api/cart — view active cart. */
export function getCart() {
  return apiRequest("/api/cart", { method: "GET", token: requireToken() });
}

/**
 * POST /api/cart/items
 * @param {string} dishId
 * @param {number} [quantity=1]
 */
export function addCartItem(dishId, quantity = 1) {
  const dish_id = String(dishId ?? "").trim();
  if (!dish_id) throw new Error("dish_id is required.");
  const qty = Number(quantity);
  if (!Number.isInteger(qty) || qty < 1) {
    throw new Error("Quantity must be a positive whole number.");
  }
  return apiRequest("/api/cart/items", {
    method: "POST",
    token: requireToken(),
    body: { dish_id, quantity: qty },
  });
}

/**
 * PATCH /api/cart/items/{dish_id}
 * @param {string} dishId
 * @param {number} quantity
 */
export function updateCartItem(dishId, quantity) {
  const dish_id = String(dishId ?? "").trim();
  if (!dish_id) throw new Error("dish_id is required.");
  const qty = Number(quantity);
  if (!Number.isInteger(qty) || qty < 1) {
    throw new Error("Quantity must be a positive whole number.");
  }
  return apiRequest(`/api/cart/items/${encodeURIComponent(dish_id)}`, {
    method: "PATCH",
    token: requireToken(),
    body: { quantity: qty },
  });
}

/**
 * DELETE /api/cart/items/{dish_id}
 * @param {string} dishId
 */
export function removeCartItem(dishId) {
  const dish_id = String(dishId ?? "").trim();
  if (!dish_id) throw new Error("dish_id is required.");
  return apiRequest(`/api/cart/items/${encodeURIComponent(dish_id)}`, {
    method: "DELETE",
    token: requireToken(),
  });
}

/** DELETE /api/cart — clear all items. */
export function clearCart() {
  return apiRequest("/api/cart", { method: "DELETE", token: requireToken() });
}

/**
 * Load the active cart, creating one when GET returns not found.
 * @returns {Promise<object>}
 */
export async function ensureCart() {
  try {
    return await getCart();
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (/not found/i.test(message) || /active cart/i.test(message)) {
      return createOrGetCart();
    }
    throw error;
  }
}
