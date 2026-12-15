// Import the function that defines the build tool settings.
import { defineConfig } from 'vite';
// Import the React plugin for the build tool.
import react from '@vitejs/plugin-react';
// Import the Tailwind CSS plugin for the build tool.
import tailwindcss from '@tailwindcss/vite';

// The browser only ever calls its own origin; /api is proxied to the FastAPI backend.
// Read the backend address from the settings, with a default for local work.
const target = process.env.VITE_API_TARGET || 'http://127.0.0.1:8001';

// Export the settings of the build tool.
export default defineConfig({
  // Use the React and Tailwind plugins.
  plugins: [react(), tailwindcss()],
  // Run the dev server on port 5173 and pass API and health calls to the backend.
  server: { port: 5173, proxy: { '/api': target, '/health': target } },
  // Run the preview server on port 4173 with the same proxy.
  preview: { port: 4173, proxy: { '/api': target, '/health': target } },
  // Set up the tests: a fake browser, a setup file and which test files to run.
  test: { environment: 'jsdom', setupFiles: './src/test/setup.js', include: ['src/**/*.test.{js,jsx}'] },
});
