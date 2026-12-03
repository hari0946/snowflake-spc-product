import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

// The browser only ever calls its own origin; /api is proxied to the FastAPI backend.
const target = process.env.VITE_API_TARGET || 'http://127.0.0.1:8001';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173, proxy: { '/api': target, '/health': target } },
  preview: { port: 4173, proxy: { '/api': target, '/health': target } },
  test: { environment: 'jsdom', setupFiles: './src/test/setup.js', include: ['src/**/*.test.{js,jsx}'] },
});
