"""python -m mmrag [folder]   (configure with environment variables, see README)"""
import os
import sys

from .llm import LLMUnavailable, make_llm
from .server import make_server
from .service import Library


def main():
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "8000"))
    token = os.environ.get("MMRAG_TOKEN") or None
    if host not in ("127.0.0.1", "localhost", "::1") and not token:
        sys.exit("Refusing to listen on a non-loopback address without MMRAG_TOKEN set.")
    roots = [r for r in os.environ.get("MMRAG_ALLOWED_ROOTS", "").split(os.pathsep) if r] or [os.getcwd()]
    initial = sys.argv[1] if len(sys.argv) > 1 else None
    if initial:
        roots.append(os.path.abspath(initial))
    try:
        llm = make_llm()
    except LLMUnavailable as exc:
        print(f"Model not available ({exc}); running offline.", file=sys.stderr)
        llm = None
    lib = Library(roots, llm=llm)
    if initial:
        info = lib.ingest(initial)
        print(f"Ingested {info['files']} files ({info['chunks']} chunks) from {initial}; collection_id={info['collection_id']}")
    hosts = os.environ.get("MMRAG_ALLOWED_HOSTS")
    server = make_server(lib, host, port, token, hosts.split(",") if hosts else None)
    print(f"Multimodal RAG on http://{host}:{port}  ({'model' if llm else 'offline'} mode)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
