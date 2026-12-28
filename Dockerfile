FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY backend ./backend
RUN pip install --no-cache-dir -e .
COPY eval ./eval
EXPOSE 8000
CMD ["uvicorn", "faultline.api.app:app", "--app-dir", "backend", "--host", "0.0.0.0"]
