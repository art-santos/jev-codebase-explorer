# src/adapters/disk_file_system.py
import hashlib
import os
from pathlib import Path
from src.domain.ports import IFileSystem
from src.domain.value_objects import CodeSpan

DEFAULT_IGNORES = [
    "node_modules",
    ".git",
    ".venv",
    "venv",
    ".jev",
    "__pycache__",
    ".pytest_cache",
    "dist",
    "build",
    ".next",
    ".cache",
]

DEFAULT_EXTENSIONS = {
    ".py", ".ts", ".js", ".tsx", ".jsx", ".go", ".rs", ".java",
    ".c", ".cpp", ".h", ".hpp", ".cs", ".php", ".rb", ".json",
    ".yaml", ".yml", ".toml", ".sql", ".sh", ".tsp", ".md", ".env", ".feature",
}

class DiskFileSystem(IFileSystem):
    def read_text(self, file_path: str) -> str:
        return Path(file_path).read_text(encoding="utf-8", errors="replace")

    def write_text(self, file_path: str, content: str) -> None:
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    def get_mtime(self, file_path: str) -> float:
        return Path(file_path).stat().st_mtime

    def compute_hash(self, file_path: str) -> str:
        data = Path(file_path).read_bytes()
        return hashlib.sha256(data).hexdigest()

    def list_files(self, root_path: str, ignore_patterns: list[str] | None = None) -> list[str]:
        root = Path(root_path).resolve()

        # Try git ls-files to strictly respect .gitignore
        git_dir = root / ".git"
        if git_dir.exists():
            try:
                import subprocess
                res = subprocess.run(
                    ["git", "ls-files", "-co", "--exclude-standard"],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if res.returncode == 0:
                    raw_files = [
                        f.strip() for f in res.stdout.splitlines()
                        if f.strip()
                        and not f.strip().startswith((".jev/", ".git/", ".turbo/"))
                        and not f.strip().endswith(".md")
                        and "node_modules" not in f.strip().split("/")
                    ]
                    return sorted(raw_files)
            except Exception:
                pass

        ignores = set(DEFAULT_IGNORES)
        if ignore_patterns:
            ignores.update(ignore_patterns)

        results: list[str] = []
        for dirpath, dirnames, filenames in os.walk(root):
            # Prune ignored directory trees in-place
            dirnames[:] = [d for d in dirnames if d not in ignores and not d.startswith(".")]

            for fname in filenames:
                if fname.startswith("."):
                    continue
                ext = os.path.splitext(fname)[1].lower()
                if ext in DEFAULT_EXTENSIONS:
                    full_p = os.path.join(dirpath, fname)
                    rel_p = os.path.relpath(full_p, root)
                    results.append(rel_p)

        return sorted(results)

    def apply_span_replacement(self, file_path: str, span: CodeSpan, replacement: str) -> None:
        content = self.read_text(file_path)
        lines = content.splitlines(keepends=True)

        if not lines and (span.start.line > 1 or span.end.line > 1):
            raise IndexError(f"File {file_path} is empty, cannot apply span {span}")

        # Lines are 1-indexed, columns are 0-indexed
        start_line_idx = span.start.line - 1
        end_line_idx = span.end.line - 1

        if start_line_idx >= len(lines) or end_line_idx >= len(lines):
            raise IndexError(
                f"Span {span} exceeds total lines ({len(lines)}) in {file_path}"
            )

        start_char = sum(len(lines[i]) for i in range(start_line_idx)) + span.start.col
        end_char = sum(len(lines[i]) for i in range(end_line_idx)) + span.end.col

        new_content = content[:start_char] + replacement + content[end_char:]
        self.write_text(file_path, new_content)
