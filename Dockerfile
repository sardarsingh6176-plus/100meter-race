FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
RUN apt-get update && apt-get install -y --no-install-recommends libosmesa6 libegl1 libgl1  libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV UV_LINK_MODE=copy
ENV PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml ./
COPY uv.lock ./ 
COPY .python-version .
RUN uv sync --frozen --no-dev
COPY *.py ./
COPY run.sh ./
RUN chmod +x run.sh
RUN ./run.sh tracks
CMD ["./run.sh","check"]


