import {defineConfig} from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  build: {outDir: 'dist/phase7', emptyOutDir: false, rollupOptions: {input: 'phase7.html'}},
})
