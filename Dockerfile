FROM python:3.12-slim
WORKDIR /srv
COPY pyproject.toml ./
COPY modelserve ./modelserve
RUN pip install --no-cache-dir . && mkdir runtime && chown -R 10001:10001 runtime
COPY config ./config
USER 10001:10001
EXPOSE 8000
CMD ["modelserve", "serve", "--host", "0.0.0.0", "--config", "config/compose.json"]
