import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import { viteStaticCopy } from 'vite-plugin-static-copy'

const proxy = {
  '/api': {
    target: process.env.DOCUMENT_API_PROXY_TARGET || 'http://127.0.0.1:8000',
    changeOrigin: true,
  },
}

export default defineConfig({
  plugins: [react(), tailwindcss(), viteStaticCopy({
    targets: ['cmaps', 'standard_fonts', 'wasm', 'iccs'].map((directory) => ({
      src: `node_modules/pdfjs-dist/${directory}`,
      dest: 'pdfjs',
      rename: { stripBase: 2 },
    })),
  })],
  server: { proxy },
  preview: { proxy },
})
