# What an agent works in: Python and numpy, with no solver code, weights or answers.
FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.5.4
WORKDIR /work
