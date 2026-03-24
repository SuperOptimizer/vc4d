# Build stage
FROM rust:1.82-bookworm AS builder
WORKDIR /app
COPY . .
RUN cargo build --release -p vc4d-server

# Runtime stage
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/vc4d-server /usr/local/bin/
EXPOSE 3333
ENTRYPOINT ["vc4d-server"]
CMD ["--data", "/data", "--port", "3333"]
