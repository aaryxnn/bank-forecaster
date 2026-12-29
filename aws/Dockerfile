# Build the Rust simulator as a wheel, so the final image has no compiler in it.
FROM ghcr.io/pyo3/maturin:v1.17.3 AS rust
COPY rust /io
RUN maturin build --release --locked --out /wheels

FROM public.ecr.aws/lambda/python:3.12
COPY --from=rust /wheels /wheels
COPY pyproject.toml README.md /app/
COPY src /app/src
RUN pip install --no-cache-dir /wheels/*.whl /app
# Lambda can only write to /tmp.
ENV MPLCONFIGDIR=/tmp NUMBA_CACHE_DIR=/tmp
CMD ["bank_forecaster.cloud.handler"]
