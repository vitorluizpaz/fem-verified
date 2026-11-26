FROM dolfinx/dolfinx:stable

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python3 -m pip install --no-cache-dir -e ".[plot]"

COPY tests ./tests

CMD ["pytest", "-q"]
