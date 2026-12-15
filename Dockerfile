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

# Start from a small official Python 3.11 image.
FROM python:3.11-slim

# Set three environment variables: do not write bytecode files, do not buffer output, and say where the static files are.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 STATIC_DIR=/srv/static
# Work inside the folder /srv from now on.
WORKDIR /srv

# Copy the list of Python packages into the image.
COPY backend/requirements.txt ./requirements.txt
# Install those packages without keeping the download cache.
RUN pip install --no-cache-dir -r requirements.txt

# Copy the app's code into the image.
COPY backend/app ./app

# Create a normal user without a home folder, so the app does not run as the administrator.
RUN useradd --no-create-home --uid 10001 appuser
# Run everything after this as that user.
USER appuser

# Tell Docker that the app listens on port 8000.
EXPOSE 8000
# Start the app with uvicorn on all network addresses at port 8000.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
