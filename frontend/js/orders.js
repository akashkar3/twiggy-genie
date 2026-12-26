/**
 * Authenticated order preview, placement, history, tracking, and cancellation.
 * Bodies match OrderPreviewRequest / OrderCreate — totals are never client-supplied.
 */

import { apiRequest } from "./api.js";
import { getStoredToken } from "./auth.js";

function requireToken() {
  const token = getStoredToken();
  if (!token) {
    throw new Error("Start an evaluation session before managing orders.");
  }
  return token;
}

/**
 * POST /api/orders/preview
 * @param {{ high_value_confirmed?: boolean }} [options]
 */
export function previewOrder(options = {}) {
  const body = {};
  if (options.high_value_confirmed === true) {
    body.high_value_confirmed = true;
  } else if (options.high_value_confirmed === false) {
    body.high_value_confirmed = false;
  }
  return apiRequest("/api/orders/preview", {
    method: "POST",
    token: requireToken(),
    body,
  });
}

/**
 * POST /api/orders — always send the server confirmation_id from preview.
 * @param {string} confirmationId
 */
export function placeOrder(confirmationId) {
  const confirmation_id = String(confirmationId ?? "").trim();
  if (!confirmation_id) {
    throw new Error("A server confirmation_id is required to place an order.");
  }
  return apiRequest("/api/orders", {
    method: "POST",
    token: requireToken(),
    body: { confirmation_id },
  });
}

/** GET /api/orders */
export function listOrders() {
  return apiRequest("/api/orders", { method: "GET", token: requireToken() });
}

/**
 * GET /api/orders/{order_id}
 * @param {string} orderId
 */
export function getOrder(orderId) {
  const id = String(orderId ?? "").trim();
  if (!id) throw new Error("order_id is required.");
  return apiRequest(`/api/orders/${encodeURIComponent(id)}`, {
    method: "GET",
    token: requireToken(),
  });
}

/**
 * GET /api/orders/{order_id}/track
 * @param {string} orderId
 */
export function trackOrder(orderId) {
  const id = String(orderId ?? "").trim();
  if (!id) throw new Error("order_id is required.");
  return apiRequest(`/api/orders/${encodeURIComponent(id)}/track`, {
    method: "GET",
    token: requireToken(),
  });
}

/**
 * POST /api/orders/{order_id}/cancel
 * @param {string} orderId
 */
export function cancelOrder(orderId) {
  const id = String(orderId ?? "").trim();
  if (!id) throw new Error("order_id is required.");
  return apiRequest(`/api/orders/${encodeURIComponent(id)}/cancel`, {
    method: "POST",
    token: requireToken(),
  });
}

/**
 * Whether the preview is ready for an explicit place-order click.
 * @param {object | null | undefined} preview
 */
export function canPlaceFromPreview(preview) {
  if (!preview?.confirmation_id) return false;
  if (preview.high_value_confirmation_required === true) {
    return preview.high_value_confirmed === true;
  }
  return true;
}
