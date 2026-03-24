import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    port: 8080,
    proxy: {
      '/api': 'http://localhost:3333',
      '/mcp': 'http://localhost:3333',
    },
  },
  build: {
    target: 'esnext',
  },
});
