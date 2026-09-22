import os
import sys
import json
import time
import re
import subprocess
from http.server import HTTPServer, BaseHTTPRequestHandler
import numpy as np

# Ensure laya is importable
import laya

HOST = "127.0.0.1"
PORT = 8765
MODEL_SUBFOLDER = os.environ.get("LAYA_SUBFOLDER", "multilingual")

print(f"[LayaServer] Initializing Laya decision model (subfolder={MODEL_SUBFOLDER})...")
agent = laya.load("convaiinnovations/laya", subfolder=MODEL_SUBFOLDER)
embed_fn = laya.embed_fn_from_agent(agent, max_length=128, batch_size=32)
print("[LayaServer] Model loaded successfully.")

STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
    "during", "each", "few", "find", "for", "from", "further", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other",
    "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't",
    "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}

def extract_keywords(query: str) -> list[str]:
    """Extract search tokens from natural language query."""
    tokens = re.findall(r"[A-Za-z0-9_#\-\.]+", query)
    keywords = [t for t in tokens if t.lower() not in STOP_WORDS and len(t) > 1]
    return keywords if keywords else tokens

def get_file_snippet(file_path: str, center_line: int, context_lines: int = 3) -> tuple[int, int, str]:
    """Read context lines around center_line (1-indexed)."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        start = max(1, center_line - context_lines)
        end = min(len(lines), center_line + context_lines)
        snippet_lines = lines[start - 1 : end]
        return start, end, "".join(snippet_lines)
    except Exception:
        return center_line, center_line, ""

def search_and_rank(
    query: str,
    search_path: str,
    pattern: str = None,
    limit: int = 5,
    include_glob: str = None,
    max_candidates: int = 30
) -> dict:
    t_start = time.time()
    search_path = os.path.abspath(search_path or os.getcwd())

    # Build ripgrep pattern
    if not pattern:
        keywords = extract_keywords(query)
        if keywords:
            # Match any of the extracted keywords
            pattern = "|".join(re.escape(k) for k in keywords)
        else:
            pattern = "."

    cmd = [
        "rg", "-i", "--json", "-m", "4",
        "--glob", "!node_modules/**",
        "--glob", "!.git/**",
        "--glob", "!dist/**",
        "--glob", "!build/**",
        "--glob", "!.next/**",
        "--glob", "!*.lock",
        "--glob", "!*-lock.json",
        pattern,
        search_path
    ]
    if include_glob:
        for g in include_glob.split(","):
            cmd.extend(["--glob", g.strip()])

    # Run rg
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        rg_output = proc.stdout
    except subprocess.TimeoutExpired:
        rg_output = ""
    except Exception as e:
        return {"error": f"Failed to execute ripgrep: {str(e)}"}

    raw_candidates = []
    seen_spans = set()

    for line in rg_output.splitlines():
        if len(raw_candidates) >= max_candidates:
            break
        try:
            data = json.loads(line)
            if data.get("type") == "match":
                file_p = data["data"]["path"]["text"]
                line_no = data["data"]["line_number"]
                span_key = (file_p, line_no // 6)  # cluster nearby lines
                if span_key in seen_spans:
                    continue
                seen_spans.add(span_key)

                start_line, end_line, snippet = get_file_snippet(file_p, line_no, context_lines=3)
                if snippet.strip():
                    raw_candidates.append({
                        "file": file_p,
                        "line": line_no,
                        "start_line": start_line,
                        "end_line": end_line,
                        "snippet": snippet
                    })
        except Exception:
            continue

    if not raw_candidates:
        return {
            "query": query,
            "count": 0,
            "results": [],
            "latency_ms": round((time.time() - t_start) * 1000, 1)
        }

    # Semantic reranking with Laya
    cand_texts = [c["snippet"] for c in raw_candidates]
    cand_embs = embed_fn(cand_texts)
    q_emb = embed_fn([query])

    cand_norm = cand_embs / np.maximum(np.linalg.norm(cand_embs, axis=-1, keepdims=True), 1e-9)
    q_norm = q_emb / np.maximum(np.linalg.norm(q_emb, axis=-1, keepdims=True), 1e-9)
    scores = np.dot(cand_norm, q_norm.T).squeeze()

    if isinstance(scores, (float, np.floating)):
        scores = [float(scores)]
    else:
        scores = [float(s) for s in scores]

    for cand, score in zip(raw_candidates, scores):
        cand["score"] = round(score, 4)

    ranked = sorted(raw_candidates, key=lambda x: x["score"], reverse=True)[:limit]

    # Clean relative paths if inside search_path
    for r in ranked:
        try:
            rel = os.path.relpath(r["file"], search_path)
            r["rel_path"] = rel
        except ValueError:
            r["rel_path"] = r["file"]

    return {
        "query": query,
        "search_path": search_path,
        "candidates_scanned": len(raw_candidates),
        "count": len(ranked),
        "results": ranked,
        "latency_ms": round((time.time() - t_start) * 1000, 1)
    }

class LayaRequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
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
            self._send_json(200, {
                "status": "ok",
                "model": "convaiinnovations/laya",
                "uptime": "active"
            })
        else:
            self._send_json(404, {"error": "Not Found"})

    def do_POST(self):
        if self.path == "/search":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                payload = json.loads(body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON payload"})
                return

            query = payload.get("query", "")
            if not query:
                self._send_json(400, {"error": "Missing 'query' field"})
                return

            search_path = payload.get("path", ".")
            pattern = payload.get("pattern")
            limit = payload.get("limit", 5)
            include_glob = payload.get("include")

            result = search_and_rank(
                query=query,
                search_path=search_path,
                pattern=pattern,
                limit=limit,
                include_glob=include_glob
            )
            self._send_json(200, result)

        elif self.path == "/rerank":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                payload = json.loads(body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON payload"})
                return

            query = payload.get("query", "")
            candidates = payload.get("candidates", [])
            if not query or not candidates:
                self._send_json(400, {"error": "Missing 'query' or 'candidates'"})
                return

            cand_embs = embed_fn(candidates)
            q_emb = embed_fn([query])

            cand_norm = cand_embs / np.maximum(np.linalg.norm(cand_embs, axis=-1, keepdims=True), 1e-9)
            q_norm = q_emb / np.maximum(np.linalg.norm(q_emb, axis=-1, keepdims=True), 1e-9)
            scores = np.dot(cand_norm, q_norm.T).squeeze()

            if isinstance(scores, (float, np.floating)):
                scores = [float(scores)]
            else:
                scores = [float(s) for s in scores]

            ranked_indices = np.argsort(scores)[::-1]
            results = [
                {"index": int(idx), "text": candidates[idx], "score": round(scores[idx], 4)}
                for idx in ranked_indices
            ]
            self._send_json(200, {"query": query, "results": results})
        else:
            self._send_json(404, {"error": "Not Found"})

    def log_message(self, format, *args):
        # Concise logging
        sys.stderr.write(f"[LayaServer] {self.address_string()} - {format % args}\n")

def run_server():
    pid_file = "/tmp/laya_server.pid"
    with open(pid_file, "w") as f:
        f.write(str(os.getpid()))

    server = HTTPServer((HOST, PORT), LayaRequestHandler)
    print(f"[LayaServer] Serving on http://{HOST}:{PORT} (PID {os.getpid()})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LayaServer] Stopping server...")
        server.server_close()
    finally:
        if os.path.exists(pid_file):
            os.remove(pid_file)

if __name__ == "__main__":
    run_server()
