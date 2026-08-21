# syntax=docker/dockerfile:1.7
#
# Single-stage container that builds the Vite client bundle and runs the
# match server. `tsx` + `typescript` + `vite` live under `dependencies` (not
# devDependencies) because tsx is the production runtime and the other two
# are required during the image build; declaring them as deps means they
# install correctly no matter what NODE_ENV the build env sets.

FROM node:20-alpine

WORKDIR /app

# `better-sqlite3` ships a native addon. Prebuilt binaries exist for most
# Node versions but can miss musl + Node-20 combinations; we install a
# toolchain so `npm ci` can fall through to `node-gyp` when needed. The
# install step removes the toolchain after the fact to keep the final
# image lean.
RUN apk add --no-cache --virtual .build-deps python3 make g++ \
    && apk add --no-cache sqlite-libs ca-certificates

# Litestream: continuous SQLite -> Cloudflare R2 backup (see litestream.yml
# and docker-entrypoint.sh). The linux-amd64 release is a static Go binary,
# so it runs on alpine/musl; `litestream version` verifies that at build time.
ARG LITESTREAM_VERSION=v0.3.13
RUN wget -qO /tmp/litestream.tar.gz \
      "https://github.com/benbjohnson/litestream/releases/download/${LITESTREAM_VERSION}/litestream-${LITESTREAM_VERSION}-linux-amd64.tar.gz" \
    && tar -C /usr/local/bin -xzf /tmp/litestream.tar.gz litestream \
    && rm /tmp/litestream.tar.gz \
    && litestream version

# Install deps first so the layer caches across source-only changes.
# `tsx`, `typescript`, and `vite` are declared as production `dependencies`
# in package.json (not devDependencies), so a plain `npm ci` installs them
# regardless of what NODE_ENV the remote builder sets. A BuildKit cache
# mount on /root/.npm makes repeat builds use previously downloaded
# tarballs, so only lockfile changes trigger a slow re-fetch.
COPY package.json package-lock.json* ./
RUN --mount=type=cache,target=/root/.npm \
    npm ci --prefer-offline --no-audit --no-fund

# Source: copy top-level directories explicitly so we never drag local
# editor junk (.vscode, node_modules, dist, etc.) into the image.
COPY tsconfig.json vite.config.js index.html ./
COPY game ./game
COPY protocol ./protocol
COPY bot ./bot
COPY server ./server
COPY modes ./modes
COPY ui ./ui
COPY lobby ./lobby
COPY main.ts ./main.ts
# `public/` holds the static assets Vite copies into dist/ at build time,
# including the bot model weights the client fetches at runtime
# (`/models/gen3/weights.json`). Without this the deployed server would
# 404 on the weights and AlphaBlotto would fail to load.
COPY public ./public

# Build the static client into /app/dist; the server picks it up via
# STATIC_DIR below.
RUN npm run build

# Drop the native build toolchain now that everything that needs it has
# been compiled. Shaves ~200 MB off the deployed image.
RUN apk del --no-network .build-deps

ENV NODE_ENV=production \
    PORT=8080 \
    STATIC_DIR=/app/dist

EXPOSE 8080

# Litestream config + entrypoint. The entrypoint runs the server under
# Litestream when R2 is configured (restore-on-boot + continuous replication),
# and otherwise runs the server directly. Litestream (or tsx) is PID 1 so
# SIGTERM on Fly redeploys reaches the shutdown handler and the final WAL is
# flushed to R2.
COPY litestream.yml /etc/litestream.yml
COPY docker-entrypoint.sh ./docker-entrypoint.sh
RUN chmod +x ./docker-entrypoint.sh

CMD ["./docker-entrypoint.sh"]
