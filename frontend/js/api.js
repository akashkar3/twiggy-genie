/**
 * Reusable fetch wrapper for the Twiggy Genie FastAPI backend.
 * Prefer same-origin when the UI is served by FastAPI (avoids CORS).
 */

function resolveApiBaseUrl() {
  if (typeof window !== "undefined" && /^https?:$/.test(window.location.protocol)) {
    return "";
  }
  return "http://127.0.0.1:8000";
}

export const API_BASE_URL = resolveApiBaseUrl();

/**
 * Normalize FastAPI / network failures into readable Error messages.
 * @param {Response} response
 * @returns {Promise<string>}
 */
async function readErrorMessage(response) {
  const fallback = `Request failed (${response.status} ${response.statusText || "Error"})`;

  try {
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      const payload = await response.json();
      if (typeof payload?.detail === "string" && payload.detail.trim()) {
        return payload.detail;
      }
      if (Array.isArray(payload?.detail)) {
        const parts = payload.detail
          .map((item) => {
            if (typeof item === "string") return item;
            if (item && typeof item.msg === "string") {
              const loc = Array.isArray(item.loc) ? item.loc.join(".") : "";
              return loc ? `${loc}: ${item.msg}` : item.msg;
            }
            return null;
          })
          .filter(Boolean);
        if (parts.length) return parts.join(" · ");
      }
      if (typeof payload?.message === "string" && payload.message.trim()) {
        return payload.message;
      }
    } else {
      const text = (await response.text()).trim();
      if (text) return text.slice(0, 280);
    }
  } catch {
    // Fall through to status-based message.
  }

  if (response.status === 401) return "Authentication failed. Start a new evaluation session.";
  if (response.status === 403) return "You do not have permission for this action.";
  if (response.status === 404) return "The requested resource was not found.";
  if (response.status === 409) return "This action conflicts with the current server state.";
  if (response.status === 410) return "This resource has expired. Refresh and try again.";
  if (response.status === 422) return "The request was rejected as invalid.";
  if (response.status === 503) return "The API or database is temporarily unavailable.";
  return fallback;
}

/**
 * Authenticated JSON API request.
 * @param {string} path Absolute path beginning with /
 * @param {{
 *   method?: string,
 *   body?: unknown,
 *   token?: string | null,
 *   signal?: AbortSignal,
 * }} [options]
 * @returns {Promise<any>}
 */
export async function apiRequest(path, options = {}) {
  const { method = "GET", body, token = null, signal } = options;
  const headers = new Headers();

  if (body !== undefined) {
    headers.set("Content-Type", "application/json");
  }
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (error?.name === "AbortError") throw error;
    const target = API_BASE_URL || window.location.origin;
    throw new Error(
      `Could not reach the Twiggy Genie API at ${target}. ` +
        "Confirm the server is running and open the UI from the same origin (e.g. http://127.0.0.1:8000/).",
    );
  }

  if (!response.ok) {
    throw new Error(await readErrorMessage(response));
  }

  if (response.status === 204) return null;

  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    return response.json();
  }

  return response.text();
}

/**
 * Public liveness check — no auth, no database.
 * @returns {Promise<{ status: string }>}
 */
export function checkHealth() {
  return apiRequest("/health");
}
