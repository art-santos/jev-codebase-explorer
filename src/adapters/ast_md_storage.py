# src/adapters/ast_md_storage.py
import json
import os
from pathlib import Path
from src.domain.ports import IASTMarkdownStorage
from src.domain.entities import ASTFileIndex, ASTNodeOutline

def outline_to_markdown(outline: ASTNodeOutline, relative_path: str) -> str:
    """Format an ASTNodeOutline into a concise, token-efficient markdown outline."""
    lines = [
        f"# AST Outline: `{relative_path}`",
        f"- **Total Lines:** {outline.total_lines}",
    ]
    if outline.docstring:
        lines.extend(["", "## Overview", outline.docstring.strip()])

    if outline.schemas:
        lines.extend(["", "## Schemas & Types"])
        for s in outline.schemas:
            lines.append(f"- `{s}`")

    if outline.classes:
        lines.extend(["", "## Classes"])
        for c in outline.classes:
            lines.append(f"- `{c}`")

    if outline.functions:
        lines.extend(["", "## Functions"])
        for f in outline.functions:
            lines.append(f"- `{f}`")

    if outline.test_cases:
        lines.extend(["", "## Test Cases"])
        for t in outline.test_cases:
            lines.append(f"- `{t}`")

    if outline.imports:
        lines.extend(["", "## Dependencies & Imports"])
        for imp in outline.imports:
            lines.append(f"- `{imp}`")

    lines.append("")
    return "\n".join(lines)


class AstMarkdownStorage(IASTMarkdownStorage):
    def __init__(self, root_dir: str = "."):
        self.root_dir = Path(root_dir).resolve()
        self.index_dir = self.root_dir / ".jev" / "ast_index"
        self.manifest_path = self.root_dir / ".jev" / "ast_manifest.json"

        # Ensure index dir exists
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def _get_md_relative_path(self, relative_path: str) -> str:
        # Avoid double dots, mirror exact path with .md extension
        clean_rel = relative_path.lstrip("./\\")
        return f"{clean_rel}.md"

    def save_ast_markdown(self, relative_path: str, markdown_content: str) -> str:
        md_rel = self._get_md_relative_path(relative_path)
        full_md_path = self.index_dir / md_rel
        full_md_path.parent.mkdir(parents=True, exist_ok=True)
        full_md_path.write_text(markdown_content, encoding="utf-8")
        return str(full_md_path)

    def read_ast_markdown(self, path: str) -> str:
        # Can accept source path or md path
        clean_rel = path.lstrip("./\\")
        if clean_rel.startswith(".jev/ast_index/"):
            target = self.root_dir / clean_rel
        else:
            md_rel = self._get_md_relative_path(clean_rel)
            target = self.index_dir / md_rel

        if not target.exists():
            raise FileNotFoundError(f"AST markdown index file not found for: {path} (checked {target})")
        return target.read_text(encoding="utf-8")

    def load_index_manifest(self) -> dict[str, ASTFileIndex]:
        if not self.manifest_path.exists():
            return {}

        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            manifest: dict[str, ASTFileIndex] = {}
            for rel_path, data in raw.items():
                outline_data = data.get("outline", {})
                outline = ASTNodeOutline(
                    file_path=outline_data.get("file_path", rel_path),
                    classes=outline_data.get("classes", []),
                    functions=outline_data.get("functions", []),
                    schemas=outline_data.get("schemas", []),
                    test_cases=outline_data.get("test_cases", []),
                    imports=outline_data.get("imports", []),
                    total_lines=outline_data.get("total_lines", 0),
                    docstring=outline_data.get("docstring", ""),
                )
                manifest[rel_path] = ASTFileIndex(
                    relative_path=rel_path,
                    md_relative_path=data.get("md_relative_path", f"{rel_path}.md"),
                    content_hash=data.get("content_hash", ""),
                    mtime=data.get("mtime", 0.0),
                    outline=outline,
                )
            return manifest
        except Exception:
            return {}

    def save_index_manifest(self, manifest: dict[str, ASTFileIndex]) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        raw: dict[str, dict] = {}
        for rel_path, index in manifest.items():
            raw[rel_path] = {
                "relative_path": index.relative_path,
                "md_relative_path": index.md_relative_path,
                "content_hash": index.content_hash,
                "mtime": index.mtime,
                "outline": {
                    "file_path": index.outline.file_path,
                    "classes": index.outline.classes,
                    "functions": index.outline.functions,
                    "schemas": index.outline.schemas,
                    "test_cases": index.outline.test_cases,
                    "imports": index.outline.imports,
                    "total_lines": index.outline.total_lines,
                    "docstring": index.outline.docstring,
                },
            }
        self.manifest_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
