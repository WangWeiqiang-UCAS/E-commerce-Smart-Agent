FROM node:22-alpine AS build
WORKDIR /workspace/apps/customer-widget-ts
COPY customer-widget-ts/package.json customer-widget-ts/package-lock.json ./
RUN npm ci
COPY customer-widget-ts/tsconfig.json ./
COPY customer-widget-ts/src ./src
RUN npm run build

WORKDIR /workspace/apps/agent-bff-ts
COPY agent-bff-ts/package.json agent-bff-ts/package-lock.json ./
RUN npm ci
COPY agent-bff-ts .
RUN npm run build

FROM node:22-alpine
WORKDIR /workspace/apps
ENV NODE_ENV=production
COPY --from=build /workspace/apps/customer-widget-ts ./customer-widget-ts
COPY --from=build /workspace/apps/agent-bff-ts ./agent-bff-ts
WORKDIR /workspace/apps/agent-bff-ts
RUN npm ci --omit=dev
EXPOSE 3000
CMD ["npm", "run", "start"]
