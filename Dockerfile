# One image: FastAPI (+ the built React app) on port 8000. Build context = repository root.
#
# TODO (step 9): add the Node stage once frontend/ exists, e.g.
#   FROM node:20-slim AS web
#   WORKDIR /web
#   COPY frontend/package*.json ./
#   RUN npm ci
#   COPY frontend/ ./
#   RUN npm run build
# and in the final stage:   COPY --from=web /web/dist /srv/static
# (adjust the build command / output folder to the frontend team's real setup).

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 STATIC_DIR=/srv/static
WORKDIR /srv

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/app ./app

RUN useradd --no-create-home --uid 10001 appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
