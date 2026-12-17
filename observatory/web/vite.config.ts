import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The Observatory backend (python -m observatory) serves the API and, after a build, this page on :8090.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8090", "/session": "http://127.0.0.1:8090" } },
  build: {
    chunkSizeWarningLimit: 900,
    rollupOptions: { output: { manualChunks: { three: ["three"] } } },
  },
});
