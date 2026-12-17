FROM python:3.12-slim
RUN useradd -m app
WORKDIR /app
COPY mmrag ./mmrag
COPY web ./web
USER app
ENV HOST=0.0.0.0 PORT=8000 MMRAG_ALLOWED_ROOTS=/data
EXPOSE 8000
# A non-loopback bind requires MMRAG_TOKEN; pass it at run time.
CMD ["python", "-m", "mmrag"]
