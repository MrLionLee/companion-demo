import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  base: "./",
  root: __dirname,
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5203,
    strictPort: true,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8202",
        changeOrigin: true,
        ws: true,
      },
      "/media": {
        target: "http://127.0.0.1:8202",
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: path.resolve(__dirname, "../dist/admin"),
    emptyOutDir: true,
  },
});
