# Cider.Server

**Drop-in Jev-compatible `POST /v1/systemone` and `POST /v1/classifier` HTTP server tool for .NET, powered by [`Cider.NET`](https://www.nuget.org/packages/Cider.NET/) and [`Cider.Native`](https://www.nuget.org/packages/Cider.Native/).**

## Installation

Install as a global `.NET` tool:

```sh
dotnet tool install --global Cider.Server
```

## Usage

```sh
# Start the /v1/systemone server on port 8080
cider-server --port 8080 --model jev-1.13.0

# Run a self-contained smoke test
cider-server --self-test
```

## Endpoints & Wire Contract

- `POST /v1/systemone` and `POST /v1/classifier`: Evaluates `choice`, `score`, and `noul` questions over a shared `state` or `messages` payload.
- `GET /v1/models`: Returns the served model inventory in OpenAI list format.
- `GET /health`: Health probe returning `{"status":"ok","model":"..."}`.
- **Diagnostic Headers**: `x-systemone-label-mass`, `x-systemone-branches`, and `x-systemone-cached-tokens`.
- **Error Semantics**: Returns Jev 1.13-compatible `400` / `422` validation `detail` arrays, `401` on invalid Bearer token, `502` on low label mass, and `529` (`Retry-After: 1`) when concurrent requests exceed `--max-inflight`.

## License

MIT — see [LICENSE](https://github.com/DavidObando/Cider/blob/main/LICENSE).
