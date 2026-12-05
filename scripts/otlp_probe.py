"""Minimal local OTLP/HTTP receiver for a reproducible trace smoke test."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path

from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4318)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/traces":
                self.send_error(404)
                return
            try:
                size = int(self.headers["Content-Length"])
                if not 1 <= size <= 2**20:
                    raise ValueError("Unexpected payload size")
                data = ExportTraceServiceRequest.FromString(self.rfile.read(size))
            except (ValueError, TypeError, KeyError, DecodeError):
                self.send_error(400)
                return
            with args.out.open("a", encoding="utf-8") as output:
                for resource in data.resource_spans:
                    for scope in resource.scope_spans:
                        for span in scope.spans:
                            output.write(json.dumps({
                                "name": span.name, "trace_id": span.trace_id.hex(), "kind": span.kind,
                                "span_id": span.span_id.hex(), "parent": span.parent_span_id.hex(),
                            }) + "\n")
            payload = ExportTraceServiceResponse().SerializeToString()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    HTTPServer((args.host, args.port), Receiver).serve_forever()


if __name__ == "__main__":
    main()
