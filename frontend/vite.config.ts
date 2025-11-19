import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    watch: {
      ignored: [
        '**/unused files/**',
        '**/object_distance_detection/**',
        '**/__pycache__/**'
      ]
    }
  }
});
