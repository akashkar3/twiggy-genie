/**
 * Evaluation-token authentication against POST /api/eval/token.
 * Bearer token is stored in sessionStorage only.
 */

import { apiRequest } from "./api.js";

const TOKEN_STORAGE_KEY = "twiggy_genie_bearer_token";

const ALLOWED_DIETS = new Set(["veg", "nonveg", "jain", "eggetarian"]);

/**
 * @returns {string | null}
 */
export function getStoredToken() {
  return sessionStorage.getItem(TOKEN_STORAGE_KEY);
}

/**
 * @param {string} token
 */
export function storeToken(token) {
  if (typeof token !== "string" || !token.trim()) {
    throw new Error("The API did not return a usable bearer token.");
  }
  sessionStorage.setItem(TOKEN_STORAGE_KEY, token.trim());
}

export function clearToken() {
  sessionStorage.removeItem(TOKEN_STORAGE_KEY);
}

/**
 * Parse comma-separated allergen names into the API's list[str] shape.
 * @param {string} raw
 * @returns {string[]}
 */
export function parseAllergens(raw) {
  if (!raw || !String(raw).trim()) return [];
  return String(raw)
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean);
}

/**
 * Build EvaluationTokenRequest.profile from form values.
 * Matches EvaluationProfileInput exactly — no invented fields.
 *
 * @param {{
 *   city: string,
 *   diet: string,
 *   allergens?: string,
 *   budget?: string | number | null,
 *   address?: string | null,
 * }} input
 * @returns {{
 *   diet: "veg" | "nonveg" | "jain" | "eggetarian",
 *   allergens: string[],
 *   city: string,
 *   budget?: number | null,
 *   address?: string | null,
 * }}
 */
export function buildEvaluationProfile(input) {
  const city = String(input.city ?? "").trim();
  if (!city) {
    throw new Error("City is required.");
  }
  if (city.length > 128) {
    throw new Error("City must be at most 128 characters.");
  }

  const diet = String(input.diet ?? "").trim();
  if (!ALLOWED_DIETS.has(diet)) {
    throw new Error("Diet must be veg, eggetarian, nonveg, or jain.");
  }

  const allergens = parseAllergens(input.allergens ?? "");
  if (allergens.some((name) => !name.trim())) {
    throw new Error("Allergen names must not be empty.");
  }

  /** @type {{ diet: typeof diet, allergens: string[], city: string, budget?: number | null, address?: string | null }} */
  const profile = {
    diet: /** @type {"veg" | "nonveg" | "jain" | "eggetarian"} */ (diet),
    allergens,
    city,
  };

  const budgetRaw = input.budget;
  if (budgetRaw !== undefined && budgetRaw !== null && String(budgetRaw).trim() !== "") {
    const budget = Number(budgetRaw);
    if (!Number.isInteger(budget) || budget < 0) {
      throw new Error("Budget must be a whole number of rupees (0 or greater), or left blank.");
    }
    profile.budget = budget;
  }

  const addressRaw = input.address;
  if (addressRaw !== undefined && addressRaw !== null && String(addressRaw).trim() !== "") {
    const address = String(addressRaw).trim();
    if (address.length > 500) {
      throw new Error("Address must be at most 500 characters.");
    }
    profile.address = address;
  }

  return profile;
}

/**
 * Create a fresh evaluation account/profile and persist the bearer token.
 * Request body: { profile: EvaluationProfileInput }
 *
 * @param {Parameters<typeof buildEvaluationProfile>[0]} input
 * @returns {Promise<{ token: string, profile: ReturnType<typeof buildEvaluationProfile> }>}
 */
export async function createEvaluationSession(input) {
  const profile = buildEvaluationProfile(input);
  const response = await apiRequest("/api/eval/token", {
    method: "POST",
    body: { profile },
  });

  const token = response?.token;
  storeToken(token);
  return { token, profile };
}
