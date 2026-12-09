import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

const target = process.env.VITE_API_TARGET || 'http://127.0.0.1:8000';
const snapshot = !!process.env.VITE_SNAPSHOT;   // static, shareable build: data from ./data/*.json, relative asset paths

export default defineConfig({
  plugins: [react(), tailwindcss()],
  envDir: '..',
  base: snapshot ? './' : '/',
  server: {
    port: 5173,
    proxy: { '/api': target, '/health': target },
  },
  build: {
    outDir: snapshot ? 'dist-snapshot' : 'dist',
    chunkSizeWarningLimit: 1200,
    rollupOptions: { output: { manualChunks: { maplibre: ['maplibre-gl'], charts: ['recharts'] } } },
  },
});
