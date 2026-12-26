/**
 * Authenticated catalog helpers for restaurants and menus.
 * Query params match GET /api/restaurants and GET /api/restaurants/{id}/menu.
 */

import { apiRequest } from "./api.js";
import { getStoredToken } from "./auth.js";
import { parseAllergens } from "./auth.js";

/** CatalogDiet from schemas/catalog.py */
export const CATALOG_DIETS = ["veg", "egg", "nonveg", "jain", "eggetarian"];

/**
 * @param {Record<string, string | number | boolean | string[] | null | undefined>} params
 * @returns {string}
 */
function toQueryString(params) {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === null || value === "") continue;
    if (Array.isArray(value)) {
      for (const item of value) {
        if (item === undefined || item === null || String(item).trim() === "") continue;
        search.append(key, String(item));
      }
      continue;
    }
    if (typeof value === "boolean") {
      search.set(key, value ? "true" : "false");
      continue;
    }
    search.set(key, String(value));
  }
  const qs = search.toString();
  return qs ? `?${qs}` : "";
}

/**
 * Build restaurant list filters from form values (API-supported only).
 * @param {{
 *   city?: string,
 *   cuisine?: string,
 *   diet?: string,
 *   excluded_allergens?: string | string[],
 *   jain_only?: boolean,
 *   max_price_rupees?: string | number | null,
 * }} input
 */
export function buildRestaurantFilters(input = {}) {
  /** @type {Record<string, string | number | boolean | string[]>} */
  const filters = {};

  const city = String(input.city ?? "").trim();
  if (city) filters.city = city;

  const cuisine = String(input.cuisine ?? "").trim();
  if (cuisine) filters.cuisine = cuisine;

  const diet = String(input.diet ?? "").trim();
  if (diet) {
    if (!CATALOG_DIETS.includes(diet)) {
      throw new Error("Restaurant diet filter must be veg, egg, nonveg, jain, or eggetarian.");
    }
    filters.diet = diet;
  }

  const allergens = Array.isArray(input.excluded_allergens)
    ? input.excluded_allergens.map((a) => String(a).trim()).filter(Boolean)
    : parseAllergens(String(input.excluded_allergens ?? ""));
  if (allergens.length) filters.excluded_allergens = allergens;

  if (input.jain_only === true) filters.jain_only = true;

  if (
    input.max_price_rupees !== undefined &&
    input.max_price_rupees !== null &&
    String(input.max_price_rupees).trim() !== ""
  ) {
    const maxPrice = Number(input.max_price_rupees);
    if (!Number.isInteger(maxPrice) || maxPrice < 0) {
      throw new Error("Max price must be a whole number of rupees (0 or greater).");
    }
    filters.max_price_rupees = maxPrice;
  }

  return filters;
}

/**
 * Build menu filters from form values (API-supported only).
 * @param {{
 *   diet?: string,
 *   excluded_allergens?: string | string[],
 *   jain_only?: boolean,
 *   spice_min?: string | number | null,
 *   spice_max?: string | number | null,
 *   max_price_rupees?: string | number | null,
 * }} input
 */
export function buildMenuFilters(input = {}) {
  /** @type {Record<string, string | number | boolean | string[]>} */
  const filters = {};

  const diet = String(input.diet ?? "").trim();
  if (diet) {
    if (!CATALOG_DIETS.includes(diet)) {
      throw new Error("Menu diet filter must be veg, egg, nonveg, jain, or eggetarian.");
    }
    filters.diet = diet;
  }

  const allergens = Array.isArray(input.excluded_allergens)
    ? input.excluded_allergens.map((a) => String(a).trim()).filter(Boolean)
    : parseAllergens(String(input.excluded_allergens ?? ""));
  if (allergens.length) filters.excluded_allergens = allergens;

  if (input.jain_only === true) filters.jain_only = true;

  if (
    input.spice_min !== undefined &&
    input.spice_min !== null &&
    String(input.spice_min).trim() !== ""
  ) {
    const spiceMin = Number(input.spice_min);
    if (!Number.isInteger(spiceMin) || spiceMin < 0 || spiceMin > 5) {
      throw new Error("Spice minimum must be an integer from 0 to 5.");
    }
    filters.spice_min = spiceMin;
  }

  if (
    input.spice_max !== undefined &&
    input.spice_max !== null &&
    String(input.spice_max).trim() !== ""
  ) {
    const spiceMax = Number(input.spice_max);
    if (!Number.isInteger(spiceMax) || spiceMax < 0 || spiceMax > 5) {
      throw new Error("Spice maximum must be an integer from 0 to 5.");
    }
    filters.spice_max = spiceMax;
  }

  if (
    input.max_price_rupees !== undefined &&
    input.max_price_rupees !== null &&
    String(input.max_price_rupees).trim() !== ""
  ) {
    const maxPrice = Number(input.max_price_rupees);
    if (!Number.isInteger(maxPrice) || maxPrice < 0) {
      throw new Error("Max dish price must be a whole number of rupees (0 or greater).");
    }
    filters.max_price_rupees = maxPrice;
  }

  return filters;
}

function requireToken() {
  const token = getStoredToken();
  if (!token) {
    throw new Error("Start an evaluation session before browsing restaurants.");
  }
  return token;
}

/**
 * @param {Record<string, string | number | boolean | string[]>} [filters]
 */
export function listRestaurants(filters = {}) {
  const token = requireToken();
  return apiRequest(`/api/restaurants${toQueryString(filters)}`, { token });
}

/**
 * @param {string} restaurantId
 * @param {Record<string, string | number | boolean | string[]>} [filters]
 */
export function getRestaurantMenu(restaurantId, filters = {}) {
  const token = requireToken();
  const id = String(restaurantId ?? "").trim();
  if (!id) throw new Error("A restaurant id is required.");
  return apiRequest(
    `/api/restaurants/${encodeURIComponent(id)}/menu${toQueryString(filters)}`,
    { token },
  );
}
