let csrfTokenStore: string = "";

export function setCsrfToken(token: string | undefined) {
  csrfTokenStore = token || "";
}

export function getCsrfToken(): string {
  return csrfTokenStore;
}

export class ApiError extends Error {
  status: number;
  retryAfter?: number;

  constructor(message: string, status: number, retryAfter?: number) {
    super(message);
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

export async function apiRequest<T>(
  url: string,
  options: RequestInit = {}
): Promise<T> {
  const method = (options.method || "GET").toUpperCase();
  const headers = new Headers(options.headers || {});

  if (
    options.body &&
    typeof options.body === "string" &&
    !headers.has("Content-Type")
  ) {
    headers.set("Content-Type", "application/json");
  }

  if (method !== "GET" && method !== "HEAD" && method !== "OPTIONS" && csrfTokenStore) {
    headers.set("X-CSRF-Token", csrfTokenStore);
  }

  const res = await fetch(url, {
    ...options,
    credentials: "include",
    headers
  });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) {
        detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // ignore non-json error body
    }
    const retryHdr = res.headers.get("Retry-After");
    throw new ApiError(detail, res.status, retryHdr ? Number(retryHdr) : undefined);
  }

  const contentType = res.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    return (await res.json()) as T;
  }
  return (await res.text()) as unknown as T;
}
