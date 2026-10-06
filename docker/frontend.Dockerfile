FROM node:22-bookworm-slim AS dependencies

WORKDIR /app

COPY frontend/package.json \
     frontend/package-lock.json \
     ./

RUN npm ci


FROM node:22-bookworm-slim AS builder

WORKDIR /app

COPY --from=dependencies /app/node_modules ./node_modules
COPY frontend/ ./

ARG NEXT_PUBLIC_API_BASE_URL=http://localhost:8000

ENV NEXT_PUBLIC_API_BASE_URL=${NEXT_PUBLIC_API_BASE_URL}

RUN npm run build -- --webpack


FROM node:22-bookworm-slim AS runtime

ENV NODE_ENV=production

WORKDIR /app

COPY --from=builder --chown=node:node /app /app

RUN npm prune --omit=dev

USER node

EXPOSE 3000

CMD ["npm", "start"]
