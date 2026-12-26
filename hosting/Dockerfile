# The site for a small server: what takes torch was worked out at home. From the repository:
#
#     docker build -f hosting/Dockerfile -t air65-site .
FROM python:3.12-slim
RUN pip install --no-cache-dir --quiet uv
RUN useradd --create-home air65 && mkdir -p /air65/runs /home/air65/.config/air65 /home/air65/.cache \
    && chown -R air65 /air65 /home/air65
WORKDIR /air65
# The version of numpy that uv.lock names. Nothing else is needed there.
COPY pyproject.toml uv.lock ./
RUN uv export --quiet --frozen --no-default-groups --no-emit-project --no-hashes --output-file /tmp/all.txt \
    && uv pip install --system --no-cache $(sed -n 's/^\(numpy==[^ ;]*\).*/\1/p' /tmp/all.txt) \
    && rm /tmp/all.txt
COPY src src
ENV PYTHONPATH=/air65/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
USER air65
ENTRYPOINT ["python", "-m", "air65"]
