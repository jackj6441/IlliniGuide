# syntax=docker/dockerfile:1.7
#
# IlliniGuide frontend image: Vite build → nginx serve.
#
# The bundle calls the API via relative `/api/*` paths, so nginx proxies
# `/api/*` to the backend (host controlled by BACKEND_HOST env at container
# start). SPA routes fall back to index.html.

# ---------- Stage 1: builder ----------
FROM node:22-alpine AS builder

WORKDIR /app

# Deps layer — only re-runs when package files change.
COPY package.json package-lock.json ./
RUN npm ci

# Sources + build.
COPY tsconfig.json vite.config.ts index.html ./
COPY src/ ./src/

RUN npm run build

# ---------- Stage 2: runtime ----------
# nginx-unprivileged runs as uid 101 (non-root) and listens on 8080 by
# default — no `USER root` juggling required.
FROM nginxinc/nginx-unprivileged:1.27-alpine AS runtime

# Templated config: `BACKEND_HOST` gets substituted at container start via
# nginx's built-in envsubst on files under /etc/nginx/templates/.
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY proxy_api.conf /etc/nginx/proxy_api.conf

COPY --from=builder /app/dist/ /usr/share/nginx/html/

# Makes the image entrypoint export NGINX_LOCAL_RESOLVERS for the template.
ENV BACKEND_HOST=backend:8001 \
    NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD wget -q --spider http://127.0.0.1:8080/ || exit 1
