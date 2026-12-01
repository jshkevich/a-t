import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
  server: {
    port: 5173,
    // Dev-сервер отдаёт фронт на 5173, а API живёт на 8000. В проде эту же
    // роль играет nginx контейнера (frontend/nginx.conf), поэтому в dev
    // повторяем его маршруты.
    proxy: {
      '/telegram': 'http://localhost:8000',
      '/analyze': 'http://localhost:8000',
      '/semantic-search': 'http://localhost:8000',
      '/health': 'http://localhost:8000',
      '/models': 'http://localhost:8000',
    },
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.js'],
    globals: true,
  },
});

