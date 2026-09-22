# src/adapters/ripgrep_search.py
import json
import os
import re
import subprocess
from src.domain.ports import ICodeSearchEngine, RawCandidate

class RipgrepSearchEngine(ICodeSearchEngine):
    def search_candidates(self, query: str, categories: list[str], root_path: str) -> list[RawCandidate]:
        search_path = os.path.abspath(root_path)
        all_terms = re.findall(r"[A-Za-z0-9_]+", query) + categories
        keywords = [t for t in all_terms if len(t) > 2]

        pattern = "|".join(re.escape(k) for k in keywords) if keywords else "."

        cmd = [
            "rg", "-i", "--json", "-m", "5",
            "--glob", "!node_modules/**",
            "--glob", "!.git/**",
            "--glob", "!.venv/**",
            "--glob", "!.jev/**",
            "--glob", "!dist/**",
            "--glob", "!build/**",
            "--glob", "!*.lock",
            pattern,
            search_path,
        ]

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            output = proc.stdout
        except Exception:
            return []

        candidates: list[RawCandidate] = []
        seen = set()
        for line in output.splitlines():
            try:
                data = json.loads(line)
                if data.get("type") == "match":
                    file_p = data["data"]["path"]["text"]
                    line_no = data["data"]["line_number"]
                    snippet = "".join(line_data["text"] for line_data in data["data"]["submatches"])
                    key = (file_p, line_no)
                    if key not in seen:
                        seen.add(key)
                        candidates.append(
                            RawCandidate(file_path=file_p, line_number=line_no, snippet=snippet)
                        )
            except Exception:
                continue

        return candidates
