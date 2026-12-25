# The site for a server without a graphics card. Built from the folder of the repository:
#
#     docker build -f hosting/Dockerfile -t air65-site .
FROM python:3.12-slim
RUN apt-get update -qq && apt-get install -qq -y --no-install-recommends ffmpeg >/dev/null && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --quiet uv
RUN useradd --create-home air65 && mkdir -p /air65/runs /air65/logs /home/air65/.config/air65 /home/air65/.cache \
    && chown -R air65 /air65 /home/air65
WORKDIR /air65
# The versions that uv.lock names, but torch without its parts for graphics cards, which take 5 GB.
COPY pyproject.toml uv.lock ./
RUN uv export --quiet --frozen --no-default-groups --group real --no-emit-project --no-hashes --output-file /tmp/all.txt \
    && torch=$(sed -n 's/^\(torch==[0-9.]*\).*/\1/p' /tmp/all.txt) \
    && uv pip install --system --no-cache --torch-backend cpu "$torch" $(sed -n 's/^\(\(numpy\|pyserial\)==[^ ;]*\).*/\1/p' /tmp/all.txt) \
    && rm /tmp/all.txt
COPY src src
COPY policies policies
ENV PYTHONPATH=/air65/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
USER air65
ENTRYPOINT ["python", "-m", "air65"]
