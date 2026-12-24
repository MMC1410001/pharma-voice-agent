# # syntax=docker/dockerfile:1
# ARG PYTHON_VERSION=3.11.6
# FROM python:${PYTHON_VERSION}-slim
# ENV PYTHONUNBUFFERED=1
# ARG UID=10001
# RUN adduser \
#     --disabled-password \
#     --gecos "" \
#     --home "/home/appuser" \
#     --shell "/sbin/nologin" \
#     --uid "${UID}" \
#     appuser
# # Install system dependencies needed for PyAudio and building packages
# RUN apt-get update && apt-get install -y \
#     build-essential \
#     gcc \
#     python3-dev \
#     portaudio19-dev \
#     libffi-dev \
#     && rm -rf /var/lib/apt/lists/*
# # FIXED: Set WORKDIR to /app to match volume mount
# WORKDIR /app
# # Create app-specific dirs and pre-chown for persistence
# RUN mkdir -p /app/user_configs /app/user_transcripts /app/.cache && \
#     chown -R appuser:appuser /app
# COPY requirements.txt /app/
# # Install Python dependencies globally (without --user)
# RUN pip install --no-cache-dir -r /app/requirements.txt
# COPY . /app/
# # Switch to appuser for running the app
# USER appuser
# #TODO Modify port number
# EXPOSE 8092
# ENTRYPOINT ["python", "/app/main.py", "start"]





# syntax=docker/dockerfile:1
ARG PYTHON_VERSION=3.11.6
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONUNBUFFERED=1
ENV HOME=/home/appuser

ARG UID=10001
ARG GID=10001

# Create a non-root user with the same UID/GID as your host user (optional)
# To find your host UID/GID, run: id -u and id -g
# If you want to match your host user, use:
# ARG UID=1002
# ARG GID=1003

# Create user and group
RUN groupadd -g ${GID} appuser && \
    useradd -m -u ${UID} -g appuser -s /sbin/nologin appuser

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    python3-dev \
    portaudio19-dev \
    libffi-dev \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Create directories and set permissions
RUN mkdir -p /app/user_configs /app/user_transcripts /app/.cache && \
    chown -R appuser:appuser /app

# Copy requirements and install
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application files
COPY . /app/

# Ensure proper ownership of all copied files
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose port
EXPOSE 8092

# Entrypoint
ENTRYPOINT ["python", "/app/main.py", "start"]