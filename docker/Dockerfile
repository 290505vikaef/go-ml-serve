# ---- Стадия сборки Go-бинарника ----
FROM golang:1.22-bookworm AS builder
WORKDIR /app

# gcc всё-таки нужен: yalue/onnxruntime_go использует cgo (import "C").
# Но сам .so-файл ONNX Runtime на этой стадии НЕ нужен — библиотека носит
# нужные C-заголовки внутри своего же go-модуля, компилируется без внешних файлов.
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*

COPY go.mod go.sum ./
RUN go mod download

COPY api/cmd/main/main.go ./
# CGO_ENABLED=1 — здесь это уже значение по умолчанию, но пишем явно для ясности.
RUN CGO_ENABLED=1 go build -o server main.go

# ---- Финальный минимальный образ ----
FROM debian:bookworm-slim
WORKDIR /app

# Качаем сам рантайм — нужен только .so-файл, заголовки (.h) не копируем,
# они нужны были бы только компилятору C, а его у нас нет.
RUN apt-get update && apt-get install -y --no-install-recommends wget ca-certificates \
    && wget -q https://github.com/microsoft/onnxruntime/releases/download/v1.18.0/onnxruntime-linux-x64-1.18.0.tgz \
    && tar -xzf onnxruntime-linux-x64-1.18.0.tgz \
    && cp onnxruntime-linux-x64-1.18.0/lib/libonnxruntime.so* /usr/local/lib/ \
    && ldconfig \
    && rm -rf onnxruntime-linux-x64-1.18.0* \
    && apt-get purge -y wget && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*
# ca-certificates оставляем — вдруг сервер сам будет ходить по HTTPS наружу

COPY --from=builder /app/server ./
COPY pkg/model/model.onnx ./

EXPOSE 8080
CMD ["./server"]