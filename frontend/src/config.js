// Single source of truth for the backend address.
// Override at build/dev time with:  VITE_API_URL=http://myserver:5000  npm run dev
export const SERVER_URL = (import.meta.env.VITE_API_URL || 'http://localhost:5000').replace(/\/+$/, '');
export const API_BASE = `${SERVER_URL}/api`;
export const assetUrl = (p) => (!p ? '' : /^(https?:|data:)/.test(p) ? p : `${SERVER_URL}${p.startsWith('/') ? '' : '/'}${p}`);
