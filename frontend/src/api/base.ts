/** Where the API lives. Empty (the default) means same origin: `npm run dev` proxies /api to the
 *  local backend. For a separately hosted frontend such as Netlify, set VITE_API_URL at build time
 *  to the API's address, for example https://wissengraph-api.onrender.com. */
export const API_BASE: string = (import.meta.env.VITE_API_URL ?? "").trim().replace(/\/+$/, "");

export const apiUrl = (path: string): string => `${API_BASE}${path}`;
