FROM golang:1.24.11-bookworm AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -o /modelserve ./cmd/modelserve
FROM scratch
COPY --from=build /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=build /modelserve /modelserve
USER 10001:10001
ENTRYPOINT ["/modelserve"]
