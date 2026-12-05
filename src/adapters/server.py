# src/adapters/server.py
import json
import os
import sys
from http.server import HTTPServer, BaseHTTPRequestHandler
from src.adapters.disk_file_system import DiskFileSystem
from src.adapters.ast_code_parser import AstCodeParser
from src.adapters.ast_md_storage import AstMarkdownStorage
from src.adapters.laya_reranker import LayaSemanticReranker
from src.adapters.ripgrep_search import RipgrepSearchEngine
from src.adapters.ai_gateway import FastLocalAIGateway
from src.adapters.doc_dependency_resolver import DocDependencyResolver
from src.adapters.http_controller import JevServiceContainer, HttpJevController
from src.adapters.schemas import (
    IndexCodebaseRequestDTO,
    AstDiffRequestDTO,
    FindRequestDTO,
    ExpandRequestDTO,
    OutputASTRequestDTO,
    ListTargetFilesRequestDTO,
    SummarizeRequestDTO,
    BulkEditRequestDTO,
    NavTreeRequestDTO,
    NavOutlineRequestDTO,
    NavInspectRequestDTO,
    NavDepsRequestDTO,
    NavPushMemoryRequestDTO,
    NavGetMemoryRequestDTO,
    NavClearMemoryRequestDTO,
)

def create_default_container(root_dir: str = ".") -> JevServiceContainer:
    return JevServiceContainer(
        search_engine=RipgrepSearchEngine(),
        reranker=LayaSemanticReranker(),
        ast_parser=AstCodeParser(),
        storage=AstMarkdownStorage(root_dir=root_dir),
        ai_gateway=FastLocalAIGateway(),
        dependency_resolver=DocDependencyResolver(root_dir=root_dir),
        file_system=DiskFileSystem(),
        root_path=root_dir,
    )

class JevHttpHandler(BaseHTTPRequestHandler):
    controller: HttpJevController | None = None

    def _send_json(self, status: int, data: any):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, status: int, text: str):
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/markdown; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "service": "jev-codebase-rag"})
        elif self.path in ("/astDiff", "/diff"):
            c = self.controller
            if not c:
                self._send_json(500, {"error": "Controller not initialized"})
                return
            res = c.get_ast_diff(AstDiffRequestDTO())
            self._send_json(200, res)
        else:
            self._send_json(404, {"error": f"Path not found: {self.path}"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            payload = json.loads(raw)
        except Exception:
            self._send_json(400, {"error": "Invalid JSON payload"})
            return

        c = self.controller
        if not c:
            self._send_json(500, {"error": "Controller not initialized"})
            return

        try:
            if self.path in ("/indexCodebase", "/reindexCodebase"):
                dto = IndexCodebaseRequestDTO(**payload)
                res = c.index_codebase(dto)
                self._send_json(200, res)

            elif self.path == "/find":
                dto = FindRequestDTO(**payload)
                res = c.find(dto)
                self._send_json(200, res)

            elif self.path == "/expand":
                dto = ExpandRequestDTO(**payload)
                res = c.expand(dto)
                self._send_json(200, res)

            elif self.path == "/outputAST":
                dto = OutputASTRequestDTO(**payload)
                res = c.output_ast(dto)
                self._send_text(200, res)

            elif self.path == "/listTargetFiles":
                dto = ListTargetFilesRequestDTO(**payload)
                res = c.list_target_files(dto)
                self._send_json(200, res)

            elif self.path == "/summarize":
                dto = SummarizeRequestDTO(**payload)
                res = c.summarize(dto)
                self._send_json(200, res)

            elif self.path == "/bulkEdit":
                dto = BulkEditRequestDTO(**payload)
                res = c.bulk_edit(dto)
                self._send_json(200, res)

            elif self.path in ("/astDiff", "/diff"):
                dto = AstDiffRequestDTO(**payload)
                res = c.get_ast_diff(dto)
                self._send_json(200, res)

            elif self.path == "/nav/tree":
                dto = NavTreeRequestDTO(**payload)
                res = c.nav_tree(dto)
                self._send_json(200, res)

            elif self.path == "/nav/outline":
                dto = NavOutlineRequestDTO(**payload)
                res = c.nav_outline(dto)
                self._send_json(200, res)

            elif self.path == "/nav/inspect":
                dto = NavInspectRequestDTO(**payload)
                res = c.nav_inspect(dto)
                self._send_json(200, res)

            elif self.path == "/nav/deps":
                dto = NavDepsRequestDTO(**payload)
                res = c.nav_deps(dto)
                self._send_json(200, res)

            elif self.path == "/nav/memory/push":
                dto = NavPushMemoryRequestDTO(**payload)
                res = c.nav_push_memory(dto)
                self._send_json(200, res)

            elif self.path == "/nav/memory/list":
                dto = NavGetMemoryRequestDTO(**payload)
                res = c.nav_get_memory(dto)
                self._send_json(200, res)

            elif self.path == "/nav/memory/clear":
                dto = NavClearMemoryRequestDTO(**payload)
                res = c.nav_clear_memory(dto)
                self._send_json(200, res)

            else:
                self._send_json(404, {"error": f"Endpoint not found: {self.path}"})

        except Exception as e:
            self._send_json(500, {"error": str(e)})

    def log_message(self, format, *args):
        sys.stderr.write(f"[JevServer] {format % args}\n")

def run_server(port: int = 8765, root_dir: str = "."):
    container = create_default_container(root_dir)
    JevHttpHandler.controller = HttpJevController(container)
    server = HTTPServer(("127.0.0.1", port), JevHttpHandler)
    print(f"[JevServer] Serving on http://127.0.0.1:{port} (root={root_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()

if __name__ == "__main__":
    port = int(os.environ.get("JEV_PORT", "8765"))
    run_server(port=port)
