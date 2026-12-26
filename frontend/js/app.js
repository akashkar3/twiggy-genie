/**
 * Stage 1 session + Stage 2 restaurant / menu / cart UI.
 */

import { checkHealth } from "./api.js";
import {
  clearToken,
  createEvaluationSession,
  getStoredToken,
} from "./auth.js";
import {
  buildMenuFilters,
  buildRestaurantFilters,
  getRestaurantMenu,
  listRestaurants,
} from "./catalog.js";
import {
  addCartItem,
  clearCart,
  ensureCart,
  removeCartItem,
  updateCartItem,
} from "./cart.js";

import {
  previewOrder,
  placeOrder,
  canPlaceFromPreview,
  listOrders,
  getOrder,
  trackOrder,
  cancelOrder,
} from "./orders.js";


/** @type {ReturnType<typeof createEvaluationSession> extends Promise<infer T> ? T["profile"] | null : never} */
let lastProfile = null;

/** @type {Array<object>} */
let restaurantsCache = [];

/** @type {object | null} */
let currentPreview = null;

/** @type {object | null} */
let selectedRestaurant = null;

/** @type {object | null} */
let currentCart = null;
let ordersCache = [];
let selectedOrderId = null;

const els = {
  form: document.getElementById("session-form"),
  ready: document.getElementById("session-ready"),
  summary: document.getElementById("session-summary"),
  banner: document.getElementById("status-banner"),
  chip: document.getElementById("session-chip"),
  submit: document.getElementById("submit-session"),
  clearInForm: document.getElementById("clear-session"),
  endSession: document.getElementById("end-session"),
  pingHealth: document.getElementById("ping-health"),
  city: document.getElementById("city"),
  diet: document.getElementById("diet"),
  allergens: document.getElementById("allergens"),
  budget: document.getElementById("budget"),
  address: document.getElementById("address"),
  commerce: document.getElementById("commerce"),
  commerceBanner: document.getElementById("commerce-banner"),
  restaurantFilters: document.getElementById("restaurant-filters"),
  restaurantSearch: document.getElementById("restaurant-search"),
  filterCuisine: document.getElementById("filter-cuisine"),
  filterDiet: document.getElementById("filter-diet"),
  filterMaxPrice: document.getElementById("filter-max-price"),
  filterAllergens: document.getElementById("filter-allergens"),
  filterJainOnly: document.getElementById("filter-jain-only"),
  restaurantsMeta: document.getElementById("restaurants-meta"),
  restaurantsStatus: document.getElementById("restaurants-status"),
  restaurantList: document.getElementById("restaurant-list"),
  menuPanel: document.getElementById("menu-panel"),
  menuTitle: document.getElementById("menu-title"),
  menuRestaurant: document.getElementById("menu-restaurant"),
  menuBack: document.getElementById("menu-back"),
  menuFilters: document.getElementById("menu-filters"),
  menuDiet: document.getElementById("menu-diet"),
  menuMaxPrice: document.getElementById("menu-max-price"),
  menuSpiceMin: document.getElementById("menu-spice-min"),
  menuSpiceMax: document.getElementById("menu-spice-max"),
  menuAllergens: document.getElementById("menu-allergens"),
  menuJainOnly: document.getElementById("menu-jain-only"),
  menuStatus: document.getElementById("menu-status"),
  dishList: document.getElementById("dish-list"),
  cartToggle: document.getElementById("cart-toggle"),
  checkout: document.getElementById("checkout"),
  checkoutBanner: document.getElementById("checkout-banner"),
  previewButton: document.getElementById("preview-order"),
  checkoutEmpty: document.getElementById("checkout-empty"),
  checkoutPreview: document.getElementById("checkout-preview"),
  checkoutBudgetWarning: document.getElementById("checkout-budget-warning"),
  checkoutHighValue: document.getElementById("checkout-high-value"),
  previewTotal: document.getElementById("preview-total"),
  previewAddress: document.getElementById("preview-address"),
  previewExpires: document.getElementById("preview-expires"),
  previewConfirmation: document.getElementById("preview-confirmation"),
  previewBudget: document.getElementById("preview-budget"),
  previewRestaurant: document.getElementById("preview-restaurant"),
  previewItems: document.getElementById("preview-items"),
  confirmHighValue: document.getElementById("confirm-high-value"),
  placeOrder: document.getElementById("place-order"),
  refreshPreview: document.getElementById("refresh-preview"),
  checkoutPlaceHint: document.getElementById("checkout-place-hint"),
  cartCount: document.getElementById("cart-count"),
  cartPanel: document.getElementById("cart-panel"),
  cartRefresh: document.getElementById("cart-refresh"),
  cartBudgetWarning: document.getElementById("cart-budget-warning"),
  cartStatus: document.getElementById("cart-status"),
  cartItems: document.getElementById("cart-items"),
  cartSummary: document.getElementById("cart-summary"),
  cartSubtotal: document.getElementById("cart-subtotal"),
  cartBudget: document.getElementById("cart-budget"),
  cartRestaurantId: document.getElementById("cart-restaurant-id"),
  cartClear: document.getElementById("cart-clear"),
    // Order history and tracking
    orders: document.getElementById("orders"),
    ordersBanner: document.getElementById("orders-banner"),
    ordersRefresh: document.getElementById("orders-refresh"),
    ordersStatus: document.getElementById("orders-status"),
    ordersList: document.getElementById("orders-list"),
    orderDetailPanel: document.getElementById("order-detail-panel"),
    orderDetailClose: document.getElementById("order-detail-close"),
    orderDetailStatus: document.getElementById("order-detail-status"),
    orderDetailBody: document.getElementById("order-detail-body"),
    orderTrack: document.getElementById("order-track"),
    orderCancel: document.getElementById("order-cancel"),
    orderTrackResult: document.getElementById("order-track-result"),
};

/**
 * @param {"error" | "success" | "info"} tone
 * @param {string} message
 */
function showBanner(tone, message) {
  if (!els.banner) return;
  els.banner.hidden = false;
  els.banner.className = `banner banner--${tone}`;
  els.banner.textContent = message;
}

function hideBanner() {
  if (!els.banner) return;
  els.banner.hidden = true;
  els.banner.textContent = "";
  els.banner.className = "banner";
}

/**
 * @param {"error" | "success" | "info"} tone
 * @param {string} message
 */
function showCommerceBanner(tone, message) {
  if (!els.commerceBanner) return;
  els.commerceBanner.hidden = false;
  els.commerceBanner.className = `banner banner--${tone}`;
  els.commerceBanner.textContent = message;
}

function hideCommerceBanner() {
  if (!els.commerceBanner) return;
  els.commerceBanner.hidden = true;
  els.commerceBanner.textContent = "";
  els.commerceBanner.className = "banner";
}

/**
 * @param {boolean} loading
 */
function setSubmitting(loading) {
  if (!els.submit) return;
  els.submit.disabled = loading;
  els.submit.classList.toggle("is-loading", loading);
  els.submit.setAttribute("aria-busy", loading ? "true" : "false");
}

/**
 * @param {HTMLFormElement | null} form
 * @param {boolean} loading
 */
function setFormLoading(form, loading) {
  const button = form?.querySelector('button[type="submit"]');
  if (!(button instanceof HTMLButtonElement)) return;
  button.disabled = loading;
  button.classList.toggle("is-loading", loading);
  button.setAttribute("aria-busy", loading ? "true" : "false");
}

/**
 * @param {unknown} error
 * @param {string} fallback
 */
function errorMessage(error, fallback) {
  return error instanceof Error && error.message ? error.message : fallback;
}

/**
 * @param {number} rupees
 */
function formatRupees(rupees) {
  return `₹${Number(rupees).toLocaleString("en-IN")}`;
}

/**
 * @param {object | null} profile
 */
function formatProfileSummary(profile) {
  if (!profile) {
    return "Bearer token is stored for this browser tab. Profile details from this tab are unavailable after a refresh.";
  }
  const allergens =
    Array.isArray(profile.allergens) && profile.allergens.length
      ? profile.allergens.join(", ")
      : "none";
  const budget =
    typeof profile.budget === "number" ? `₹${profile.budget}` : "not set";
  const address = profile.address ? profile.address : "not set";
  return `City ${profile.city} · diet ${profile.diet} · allergens ${allergens} · budget ${budget} · address ${address}`;
}

/**
 * @param {boolean} active
 * @param {object | null} [profile]
 */
function renderSessionState(active, profile = null) {
  if (els.chip) els.chip.hidden = !active;
  if (els.form) els.form.hidden = active;
  if (els.ready) els.ready.hidden = !active;
  if (els.clearInForm) els.clearInForm.hidden = !active;
  if (els.commerce) els.commerce.hidden = !active;
  if (els.cartToggle) els.cartToggle.hidden = !active;

  if (active && els.summary) {
    els.summary.textContent = formatProfileSummary(profile ?? lastProfile);
  }
}

function resetCommerceUi() {
  restaurantsCache = [];
  selectedRestaurant = null;
  currentCart = null;
  hideCommerceBanner();
  if (els.restaurantList) els.restaurantList.innerHTML = "";
  if (els.dishList) els.dishList.innerHTML = "";
  if (els.menuPanel) els.menuPanel.hidden = true;
  if (els.restaurantsMeta) els.restaurantsMeta.textContent = "";
  if (els.restaurantsStatus) {
    els.restaurantsStatus.textContent = "Sign in to load restaurants.";
    els.restaurantsStatus.classList.remove("is-error");
  }
  if (els.menuStatus) {
    els.menuStatus.textContent = "";
    els.menuStatus.classList.remove("is-error");
  }
  renderCart(null);
}

function endSession() {
  clearToken();
  lastProfile = null;
  hideBanner();
  resetCommerceUi();
  renderSessionState(false);
  showBanner("info", "Session cleared from this tab.");
  els.city?.focus();
}

async function onSubmit(event) {
  event.preventDefault();
  hideBanner();
  setSubmitting(true);

  try {
    const { profile } = await createEvaluationSession({
      city: els.city?.value ?? "",
      diet: els.diet?.value ?? "",
      allergens: els.allergens?.value ?? "",
      budget: els.budget?.value ?? "",
      address: els.address?.value ?? "",
    });
    lastProfile = profile;
    renderSessionState(true, profile);
    showBanner(
      "success",
      "Evaluation session created. Bearer token saved in sessionStorage for this tab.",
    );
    await bootstrapCommerce();
  } catch (error) {
    showBanner("error", errorMessage(error, "Could not create an evaluation session."));
  } finally {
    setSubmitting(false);
  }
}

async function onPingHealth() {
  hideBanner();
  if (els.pingHealth) {
    els.pingHealth.disabled = true;
  }
  try {
    const health = await checkHealth();
    const status = health?.status ?? "unknown";
    showBanner("success", `API health: ${status}`);
  } catch (error) {
    showBanner("error", errorMessage(error, "Health check failed."));
  } finally {
    if (els.pingHealth) {
      els.pingHealth.disabled = false;
    }
  }
}

/**
 * @param {Array<object>} restaurants
 */
function visibleRestaurants(restaurants) {
  const query = String(els.restaurantSearch?.value ?? "")
    .trim()
    .toLowerCase();
  if (!query) return restaurants;
  return restaurants.filter((restaurant) =>
    String(restaurant.name ?? "")
      .toLowerCase()
      .includes(query),
  );
}

/**
 * @param {Array<object>} restaurants
 */
function renderRestaurants(restaurants) {
  if (!els.restaurantList || !els.restaurantsStatus || !els.restaurantsMeta) return;

  const visible = visibleRestaurants(restaurants);
  els.restaurantsMeta.textContent = `${visible.length} shown · ${restaurants.length} from API`;
  els.restaurantList.innerHTML = "";

  if (!restaurants.length) {
    els.restaurantsStatus.textContent = "No restaurants matched these filters.";
    els.restaurantsStatus.classList.remove("is-error");
    return;
  }

  if (!visible.length) {
    els.restaurantsStatus.textContent = "No restaurant names match your search.";
    els.restaurantsStatus.classList.remove("is-error");
    return;
  }

  els.restaurantsStatus.textContent = "";
  els.restaurantsStatus.classList.remove("is-error");

  for (const restaurant of visible) {
    const li = document.createElement("li");
    li.className = "result-item";

    const open = restaurant.is_open === true;
    const priceBand = Number.isFinite(restaurant.price_band)
      ? "₹".repeat(Math.max(1, Number(restaurant.price_band)))
      : "—";

    li.innerHTML = `
      <div class="result-item__top">
        <div>
          <p class="result-item__title"></p>
          <p class="result-item__meta"></p>
        </div>
        <div class="badge-row">
          <span class="badge ${open ? "badge--open" : "badge--closed"}">${open ? "Open" : "Closed"}</span>
          <span class="badge">★ ${restaurant.rating}</span>
          <span class="badge">${priceBand}</span>
        </div>
      </div>
      <div class="result-item__actions">
        <button class="btn btn--secondary btn--compact" type="button" data-action="open-menu">View menu</button>
      </div>
    `;

    const title = li.querySelector(".result-item__title");
    const meta = li.querySelector(".result-item__meta");
    if (title) title.textContent = String(restaurant.name ?? "");
    if (meta) {
      meta.textContent = `${restaurant.cuisine} · ${restaurant.city}`;
    }

    const openBtn = li.querySelector('[data-action="open-menu"]');
    openBtn?.addEventListener("click", () => {
      void openMenu(restaurant);
    });

    els.restaurantList.appendChild(li);
  }
}

async function loadRestaurants() {
  if (!els.restaurantsStatus) return;
  hideCommerceBanner();
  els.restaurantsStatus.textContent = "Loading restaurants…";
  els.restaurantsStatus.classList.remove("is-error");
  setFormLoading(els.restaurantFilters, true);

  try {
    const filters = buildRestaurantFilters({
      cuisine: els.filterCuisine?.value ?? "",
      diet: els.filterDiet?.value ?? "",
      excluded_allergens: els.filterAllergens?.value ?? "",
      jain_only: Boolean(els.filterJainOnly?.checked),
      max_price_rupees: els.filterMaxPrice?.value ?? "",
    });
    const payload = await listRestaurants(filters);
    restaurantsCache = Array.isArray(payload?.restaurants) ? payload.restaurants : [];
    renderRestaurants(restaurantsCache);
  } catch (error) {
    restaurantsCache = [];
    if (els.restaurantList) els.restaurantList.innerHTML = "";
    if (els.restaurantsMeta) els.restaurantsMeta.textContent = "";
    els.restaurantsStatus.textContent = errorMessage(error, "Could not load restaurants.");
    els.restaurantsStatus.classList.add("is-error");
    showCommerceBanner("error", errorMessage(error, "Could not load restaurants."));
  } finally {
    setFormLoading(els.restaurantFilters, false);
  }
}

/**
 * @param {object} restaurant
 */
async function openMenu(restaurant) {
  selectedRestaurant = restaurant;
  if (els.menuPanel) els.menuPanel.hidden = false;
  if (els.menuRestaurant) {
    els.menuRestaurant.textContent = `${restaurant.name} · ${restaurant.cuisine} · ${
      restaurant.is_open ? "Open" : "Closed"
    }`;
  }
  if (els.menuTitle) els.menuTitle.textContent = "Menu";
  els.menuPanel?.scrollIntoView({ behavior: "smooth", block: "start" });
  await loadMenu();
}

function closeMenu() {
  selectedRestaurant = null;
  if (els.menuPanel) els.menuPanel.hidden = true;
  if (els.dishList) els.dishList.innerHTML = "";
  if (els.menuStatus) {
    els.menuStatus.textContent = "";
    els.menuStatus.classList.remove("is-error");
  }
}

/**
 * @param {Array<object>} dishes
 */
function renderDishes(dishes) {
  if (!els.dishList || !els.menuStatus) return;
  els.dishList.innerHTML = "";

  if (!dishes.length) {
    els.menuStatus.textContent = "No dishes matched these menu filters.";
    els.menuStatus.classList.remove("is-error");
    return;
  }

  els.menuStatus.textContent = `${dishes.length} dish${dishes.length === 1 ? "" : "es"}`;
  els.menuStatus.classList.remove("is-error");

  for (const dish of dishes) {
    const li = document.createElement("li");
    li.className = "result-item";

    const allergens =
      Array.isArray(dish.allergens) && dish.allergens.length
        ? dish.allergens.join(", ")
        : "none listed";

    li.innerHTML = `
      <div class="result-item__top">
        <div>
          <p class="result-item__title"></p>
          <p class="result-item__meta"></p>
        </div>
        <div class="badge-row">
          <span class="badge"></span>
          <span class="badge">★ ${dish.rating}</span>
          <span class="badge">Spice ${dish.spice_level}/5</span>
        </div>
      </div>
      <div class="result-item__actions">
        <label>
          <span class="visually-hidden">Quantity</span>
          <input class="qty-input" type="number" min="1" step="1" value="1" inputmode="numeric" />
        </label>
        <button class="btn btn--primary btn--compact" type="button" data-action="add-dish">Add to cart</button>
      </div>
    `;

    const title = li.querySelector(".result-item__title");
    const meta = li.querySelector(".result-item__meta");
    const dietBadge = li.querySelector(".badge");
    if (title) title.textContent = String(dish.name ?? "");
    if (meta) {
      meta.textContent = `${formatRupees(dish.price_rupees)} · prep ${dish.prep_minutes} min · allergens ${allergens}${
        dish.jain_friendly ? " · Jain-friendly" : ""
      }`;
    }
    if (dietBadge) dietBadge.textContent = String(dish.veg_type ?? "");

    const qtyInput = li.querySelector(".qty-input");
    const addBtn = li.querySelector('[data-action="add-dish"]');
    addBtn?.addEventListener("click", () => {
      const quantity = Number(qtyInput instanceof HTMLInputElement ? qtyInput.value : 1);
      void onAddDish(String(dish.id), quantity, addBtn instanceof HTMLButtonElement ? addBtn : null);
    });

    els.dishList.appendChild(li);
  }
}

async function loadMenu() {
  if (!selectedRestaurant || !els.menuStatus) return;
  els.menuStatus.textContent = "Loading menu…";
  els.menuStatus.classList.remove("is-error");
  setFormLoading(els.menuFilters, true);

  try {
    const filters = buildMenuFilters({
      diet: els.menuDiet?.value ?? "",
      excluded_allergens: els.menuAllergens?.value ?? "",
      jain_only: Boolean(els.menuJainOnly?.checked),
      spice_min: els.menuSpiceMin?.value ?? "",
      spice_max: els.menuSpiceMax?.value ?? "",
      max_price_rupees: els.menuMaxPrice?.value ?? "",
    });
    const payload = await getRestaurantMenu(selectedRestaurant.id, filters);
    const dishes = Array.isArray(payload?.dishes) ? payload.dishes : [];
    renderDishes(dishes);
  } catch (error) {
    if (els.dishList) els.dishList.innerHTML = "";
    els.menuStatus.textContent = errorMessage(error, "Could not load menu.");
    els.menuStatus.classList.add("is-error");
    showCommerceBanner("error", errorMessage(error, "Could not load menu."));
  } finally {
    setFormLoading(els.menuFilters, false);
  }
}

/**
 * @param {object | null} cart
 */
function renderCart(cart) {
  currentCart = cart;
  const items = Array.isArray(cart?.items) ? cart.items : [];
  const count = items.reduce((sum, item) => sum + Number(item.quantity || 0), 0);

  if (els.cartCount) els.cartCount.textContent = String(count);

  if (!els.cartItems || !els.cartStatus || !els.cartSummary) return;

  els.cartItems.innerHTML = "";

  if (!cart) {
    els.cartStatus.textContent = "Cart is empty until you add a dish.";
    els.cartStatus.classList.remove("is-error");
    els.cartSummary.hidden = true;
    if (els.cartBudgetWarning) els.cartBudgetWarning.hidden = true;
    if (els.cartClear) els.cartClear.disabled = true;
    return;
  }

  if (!items.length) {
    els.cartStatus.textContent = "Your active cart has no items.";
    els.cartStatus.classList.remove("is-error");
  } else {
    els.cartStatus.textContent = `${items.length} line${items.length === 1 ? "" : "s"}`;
    els.cartStatus.classList.remove("is-error");
  }

  for (const item of items) {
    const li = document.createElement("li");
    li.className = "cart-item";
    li.innerHTML = `
      <div class="cart-item__top">
        <div>
          <p class="cart-item__title"></p>
          <p class="cart-item__meta"></p>
        </div>
      </div>
      <div class="cart-item__actions">
        <label>
          <span class="visually-hidden">Quantity</span>
          <input class="qty-input" type="number" min="1" step="1" inputmode="numeric" />
        </label>
        <button class="btn btn--secondary btn--compact" type="button" data-action="update-qty">Update</button>
        <button class="btn btn--ghost btn--compact" type="button" data-action="remove-item">Remove</button>
      </div>
    `;

    const title = li.querySelector(".cart-item__title");
    const meta = li.querySelector(".cart-item__meta");
    const qtyInput = li.querySelector(".qty-input");
    if (title) title.textContent = String(item.dish_name ?? item.dish_id ?? "");
    if (meta) {
      meta.textContent = `${formatRupees(item.unit_price_rupees)} each · line ${formatRupees(
        item.line_total_rupees,
      )}`;
    }
    if (qtyInput instanceof HTMLInputElement) {
      qtyInput.value = String(item.quantity ?? 1);
    }

    li.querySelector('[data-action="update-qty"]')?.addEventListener("click", () => {
      const quantity = Number(qtyInput instanceof HTMLInputElement ? qtyInput.value : 1);
      void onUpdateCartItem(String(item.dish_id), quantity);
    });
    li.querySelector('[data-action="remove-item"]')?.addEventListener("click", () => {
      void onRemoveCartItem(String(item.dish_id));
    });

    els.cartItems.appendChild(li);
  }

  els.cartSummary.hidden = false;
  if (els.cartSubtotal) els.cartSubtotal.textContent = formatRupees(cart.subtotal_rupees ?? 0);
  if (els.cartBudget) {
    els.cartBudget.textContent =
      cart.default_budget_rupees === null || cart.default_budget_rupees === undefined
        ? "not set"
        : formatRupees(cart.default_budget_rupees);
  }
  if (els.cartRestaurantId) {
    els.cartRestaurantId.textContent = cart.restaurant_id
      ? `Restaurant id: ${cart.restaurant_id}`
      : "No restaurant assigned yet";
  }

  if (els.cartBudgetWarning) {
    if (cart.exceeds_default_budget === true) {
      els.cartBudgetWarning.hidden = false;
      els.cartBudgetWarning.textContent =
        "This cart exceeds your default budget. Ordering is still allowed; this is a soft recommendation.";
    } else {
      els.cartBudgetWarning.hidden = true;
      els.cartBudgetWarning.textContent = "";
    }
  }

  if (els.cartClear) els.cartClear.disabled = items.length === 0;
}

async function refreshCart() {
  if (!getStoredToken()) {
    renderCart(null);
    return;
  }
  if (els.cartStatus) {
    els.cartStatus.textContent = "Loading cart…";
    els.cartStatus.classList.remove("is-error");
  }
  try {
    const cart = await ensureCart();
    renderCart(cart);
  } catch (error) {
    renderCart(null);
    if (els.cartStatus) {
      els.cartStatus.textContent = errorMessage(error, "Could not load cart.");
      els.cartStatus.classList.add("is-error");
    }
    showCommerceBanner("error", errorMessage(error, "Could not load cart."));
  }
}

/**
 * @param {string} dishId
 * @param {number} quantity
 * @param {HTMLButtonElement | null} button
 */
async function onAddDish(dishId, quantity, button) {
  hideCommerceBanner();
  if (button) button.disabled = true;
  try {
    await ensureCart();
    const cart = await addCartItem(dishId, quantity);
    renderCart(cart);
    showCommerceBanner("success", "Dish added to your cart.");
  } catch (error) {
    showCommerceBanner("error", errorMessage(error, "Could not add dish to cart."));
  } finally {
    if (button) button.disabled = false;
  }
}

/**
 * @param {string} dishId
 * @param {number} quantity
 */
async function onUpdateCartItem(dishId, quantity) {
  hideCommerceBanner();
  try {
    const cart = await updateCartItem(dishId, quantity);
    renderCart(cart);
    showCommerceBanner("success", "Cart quantity updated.");
  } catch (error) {
    showCommerceBanner("error", errorMessage(error, "Could not update cart item."));
    await refreshCart();
  }
}

/**
 * @param {string} dishId
 */
async function onRemoveCartItem(dishId) {
  hideCommerceBanner();
  try {
    const cart = await removeCartItem(dishId);
    renderCart(cart);
    showCommerceBanner("success", "Item removed from cart.");
  } catch (error) {
    showCommerceBanner("error", errorMessage(error, "Could not remove cart item."));
    await refreshCart();
  }
}

async function onClearCart() {
  hideCommerceBanner();
  if (els.cartClear) els.cartClear.disabled = true;
  try {
    const cart = await clearCart();
    renderCart(cart);
    showCommerceBanner("info", "Cart cleared.");
  } catch (error) {
    showCommerceBanner("error", errorMessage(error, "Could not clear cart."));
    await refreshCart();
  } finally {
    if (els.cartClear) els.cartClear.disabled = false;
  }
}

function showCheckoutBanner(tone, message) {
  if (!els.checkoutBanner) return;
  els.checkoutBanner.hidden = false;
  els.checkoutBanner.className = `banner banner--${tone}`;
  els.checkoutBanner.textContent = message;
}

function openCheckout() {
  if (!getStoredToken()) {
    showCommerceBanner("error", "Start an evaluation session first.");
    return;
  }

  if (!currentCart?.items?.length) {
    showCommerceBanner("error", "Add a dish before checkout.");
    return;
  }

  currentPreview = null;
  els.checkout.hidden = false;
  els.checkoutEmpty.hidden = false;
  els.checkoutPreview.hidden = true;
  els.placeOrder.disabled = true;
  els.checkout.scrollIntoView({
    behavior: "smooth",
    block: "start"
  });
}

function renderOrderPreview(preview) {
  currentPreview = preview;
  els.checkoutEmpty.hidden = true;
  els.checkoutPreview.hidden = false;

  els.previewTotal.textContent = formatRupees(preview.total_rupees);
  els.previewAddress.textContent = preview.delivery_address || "Not provided";
  els.previewExpires.textContent = preview.expires_at
    ? new Date(preview.expires_at).toLocaleString()
    : "—";
  els.previewConfirmation.textContent = preview.confirmation_id || "—";
  els.previewBudget.textContent =
    preview.default_budget_rupees == null
      ? "Not set"
      : formatRupees(preview.default_budget_rupees);
  els.previewRestaurant.textContent = preview.restaurant_id || "—";

  els.previewItems.replaceChildren();

  for (const item of preview.items ?? []) {
    const li = document.createElement("li");
    li.textContent =
      `${item.dish_name} × ${item.quantity} — ` +
      formatRupees(item.line_total_rupees);
    els.previewItems.appendChild(li);
  }

  els.checkoutBudgetWarning.hidden =
    preview.exceeds_default_budget !== true;

  els.checkoutBudgetWarning.textContent =
    "This order exceeds your default budget. Ordering is still allowed.";

  const highValue = preview.high_value_confirmation_required === true;

  els.checkoutHighValue.hidden = !highValue;
  els.checkoutHighValue.textContent =
    highValue ? "Additional high-value confirmation is required." : "";

  els.confirmHighValue.hidden =
    !highValue || preview.high_value_confirmed === true;

  els.placeOrder.disabled = !canPlaceFromPreview(preview);
}

async function onPreviewOrder(highValueConfirmed = false) {
  els.previewButton.disabled = true;
  els.placeOrder.disabled = true;

  try {
    const preview = await previewOrder(
      highValueConfirmed ? { high_value_confirmed: true } : {}
    );
    renderOrderPreview(preview);
    showCheckoutBanner("success", "Order preview generated successfully.");
  } catch (error) {
    showCheckoutBanner("error", errorMessage(error, "Preview failed."));
  } finally {
    els.previewButton.disabled = false;
  }
}

async function onPlaceOrder() {
  if (!canPlaceFromPreview(currentPreview)) return;

  if (!window.confirm(
    `Place order for ${formatRupees(currentPreview.total_rupees)}?`
  )) return;

  els.placeOrder.disabled = true;

  try {
    const result = await placeOrder(currentPreview.confirmation_id);
    currentPreview = null;

    showCheckoutBanner(
      "success",
      `Order placed successfully. ${result.order_id ?? result.id ?? ""}`
    );

    els.checkoutPreview.hidden = true;
    els.checkoutEmpty.hidden = false;
    els.checkoutEmpty.textContent = "Your order has been placed.";

    await refreshCart();
  } catch (error) {
    showCheckoutBanner("error", errorMessage(error, "Order placement failed."));
    els.placeOrder.disabled = false;
  }
}


function showOrdersBanner(type, message) {
  if (!els.ordersBanner) return;
  els.ordersBanner.hidden = !message;
  els.ordersBanner.className = `banner banner--${type}`;
  els.ordersBanner.textContent = message || "";
}

async function loadOrders() {
  if (!getStoredToken()) {
    showOrdersBanner("error", "Start an evaluation session first.");
    return;
  }

  els.ordersStatus.textContent = "Loading orders...";
  els.ordersRefresh.disabled = true;

  try {
    const response = await listOrders();
    ordersCache = Array.isArray(response)
      ? response
      : response.orders ?? [];

    els.ordersList.replaceChildren();

    if (!ordersCache.length) {
      els.ordersStatus.textContent = "No orders found yet.";
      return;
    }

    els.ordersStatus.textContent = `${ordersCache.length} order(s) found.`;

    for (const order of ordersCache) {
      const li = document.createElement("li");
      const button = document.createElement("button");

      button.type = "button";
      button.className = "btn btn--secondary";
      button.textContent =
        `${order.order_id} · ${order.status} · ${formatRupees(order.total_rupees)}`;

      button.addEventListener("click", () => {
        void openOrderDetails(order.order_id);
      });

      li.appendChild(button);
      els.ordersList.appendChild(li);
    }

    showOrdersBanner("success", "Order history loaded.");
  } catch (error) {
    els.ordersStatus.textContent = "Could not load order history.";
    showOrdersBanner("error", errorMessage(error, "Failed to load orders."));
  } finally {
    els.ordersRefresh.disabled = false;
  }
}

async function openOrderDetails(orderId) {
  selectedOrderId = orderId;
  els.orderDetailPanel.hidden = false;
  els.orderDetailStatus.textContent = "Loading order details...";
  els.orderDetailBody.replaceChildren();
  els.orderTrackResult.hidden = true;

  try {
    const order = await getOrder(orderId);

    els.orderDetailStatus.textContent =
      `Order ${order.order_id} · ${order.status}`;

    const details = document.createElement("div");
    details.textContent =
      `Total: ${formatRupees(order.total_rupees)}\n` +
      `Restaurant: ${order.restaurant_id}\n` +
      `Delivery address: ${order.delivery_address}\n` +
      `Created: ${new Date(order.created_at).toLocaleString()}`;

    els.orderDetailBody.replaceChildren(details);

    els.orderCancel.disabled =
      ["DELIVERED", "CANCELLED"].includes(order.status);

  } catch (error) {
    els.orderDetailStatus.textContent =
      errorMessage(error, "Could not load order details.");
  }
}

async function onTrackOrder() {
  if (!selectedOrderId) return;

  try {
    const result = await trackOrder(selectedOrderId);
    els.orderTrackResult.hidden = false;
    els.orderTrackResult.textContent =
      `Current status: ${result.status}\n` +
      `Last updated: ${new Date(result.updated_at).toLocaleString()}`;
  } catch (error) {
    els.orderTrackResult.hidden = false;
    els.orderTrackResult.textContent =
      errorMessage(error, "Tracking failed.");
  }
}

async function onCancelOrder() {
  if (!selectedOrderId) return;

  if (!window.confirm("Are you sure you want to cancel this order?")) {
    return;
  }

  els.orderCancel.disabled = true;

  try {
    await cancelOrder(selectedOrderId);
    showOrdersBanner("success", "Order cancelled successfully.");
    await openOrderDetails(selectedOrderId);
    await loadOrders();
  } catch (error) {
    showOrdersBanner("error", errorMessage(error, "Cancellation failed."));
    els.orderCancel.disabled = false;
  }
}

async function bootstrapCommerce() {
  await Promise.all([loadRestaurants(), refreshCart()]);
}

function onCartToggle() {
  els.cartPanel?.scrollIntoView({ behavior: "smooth", block: "start" });
  els.cartPanel?.classList.add("is-highlighted");
  window.setTimeout(() => els.cartPanel?.classList.remove("is-highlighted"), 1200);
}

function boot() {
  els.form?.addEventListener("submit", onSubmit);
  els.clearInForm?.addEventListener("click", endSession);
  els.endSession?.addEventListener("click", endSession);
  els.pingHealth?.addEventListener("click", onPingHealth);

  els.restaurantFilters?.addEventListener("submit", (event) => {
    event.preventDefault();
    void loadRestaurants();
  });
  els.restaurantSearch?.addEventListener("input", () => {
    renderRestaurants(restaurantsCache);
  });
  els.menuFilters?.addEventListener("submit", (event) => {
    event.preventDefault();
    void loadMenu();
  });
  els.menuBack?.addEventListener("click", closeMenu);
  els.cartToggle?.addEventListener("click", onCartToggle);
  els.cartRefresh?.addEventListener("click", () => {
    void refreshCart();
  });
  els.cartClear?.addEventListener("click", () => {
    void onClearCart();
  });
  els.cartClear?.addEventListener("click", () => {
    void onClearCart();
  });
  document.querySelectorAll('a[href="#checkout"]').forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      window.location.hash = "checkout";
      openCheckout();
    });
  });
  document.querySelectorAll('a[href="#orders"]').forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();

      const ordersSection = document.getElementById("orders");
      if (!ordersSection) return;

      window.location.hash = "orders";
      ordersSection.hidden = false;
      void loadOrders();
      ordersSection.scrollIntoView({
        behavior: "smooth",
        block: "start"
      });
    });
  });

  els.previewButton?.addEventListener("click", () => {
    void onPreviewOrder(false);
  });

  els.refreshPreview?.addEventListener("click", () => {
    void onPreviewOrder(false);
  });

  els.confirmHighValue?.addEventListener("click", () => {
    void onPreviewOrder(true);
  });

  els.placeOrder?.addEventListener("click", () => {
    void onPlaceOrder();
  });
  // Order history, details and tracking
els.ordersRefresh?.addEventListener("click", () => {
  void loadOrders();
});

els.orderDetailClose?.addEventListener("click", () => {
  els.orderDetailPanel.hidden = true;
});

els.orderTrack?.addEventListener("click", () => {
  void onTrackOrder();
});

els.orderCancel?.addEventListener("click", () => {
  void onCancelOrder();
});
  const existing = getStoredToken();
  if (existing) {
    renderSessionState(true, null);
    showBanner(
      "info",
      "A bearer token from this tab is already present. End the session to create a new evaluation profile.",
    );
    void bootstrapCommerce();
  } else {
    renderSessionState(false);
    resetCommerceUi();
  }
}

boot();
