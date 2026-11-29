export default {
  base: './',
  esbuild: { jsx: 'automatic' },
  server: {
    host: '127.0.0.1',
    watch: {
      ignored: [
        '**/test_results/**',
        '**/.venv/**',
        '**/venv/**',
        '**/__pycache__/**',
        '**/whisper_models/**',
        '**/data/**',
        '**/ckpt/**',
      ],
    },
    proxy: {
      '/speechshield': {
        target: 'http://127.0.0.1:8010',
        changeOrigin: true,
        rewrite: path => path.replace(/^\/speechshield/, ''),
      },
      '/asr': { target: 'http://127.0.0.1:8010', changeOrigin: true },
      '/results': { target: 'http://127.0.0.1:8010', changeOrigin: true },
    },
  },
  build: { sourcemap: false },
};
