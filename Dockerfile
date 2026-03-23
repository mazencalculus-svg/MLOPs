FROM python:3.12-slim AS builder
WORKDIR /src

RUN pip install poetry

COPY pyproject.toml poetry.lock README.md ./
RUN poetry config virtualenvs.create false \
    && poetry install --only main --no-interaction --no-ansi --no-root

COPY . /src
RUN pip install --user -e .

FROM python:3.12-slim AS app
WORKDIR /src
COPY --from=builder /root/.local /root/.local
COPY --from=builder /src .
ENV PATH=/root/.local/bin:$PATH
EXPOSE 8000 8501

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port 8000 & streamlit run streamlit_app.py --server.port=8501 --server.address=0.0.0.0"]