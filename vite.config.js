// Vite is the dev server for the static client. It also proxies HTTP and
// WebSocket traffic to the local match server (started by `npm run dev:server`)
// so the lobby's `/api/...` calls and the gameplay `/ws` socket all live on
// a single origin in development.

const SERVER_TARGET = 'http://localhost:8787';

export default {
  server: {
    // Bind to all interfaces so phones / other laptops on the same Wi-Fi
    // can hit the dev server at http://<your-lan-ip>:5173. The match
    // server (`:8787`) does not need a public bind because the browser
    // only ever talks to Vite, which proxies /api and /ws.
    host: true,
    watch: {
      usePolling: true,
      interval: 500,
    },
    proxy: {
      '/api': {
        target: SERVER_TARGET,
        // Keep the browser's Host (localhost:5173) so the match server derives
        // OAuth redirect URIs and sets auth cookies on the SAME origin the app
        // runs on in dev. With changeOrigin:true the Host became :8787 and the
        // Google callback / session cookie landed on the wrong origin.
        changeOrigin: false,
      },
      '/ws': {
        target: SERVER_TARGET,
        ws: true,
        changeOrigin: true,
      },
    },
  },
};
