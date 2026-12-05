# src/use_cases/index_codebase.py
import concurrent.futures
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from src.domain.ports import IFileSystem, IASTCodeParser, IASTMarkdownStorage
from src.domain.entities import ASTFileIndex
from src.adapters.ast_md_storage import outline_to_markdown
from src.adapters.structure_exporter import (
    export_structure_tree,
    export_structure_index,
    export_ast_semantic_map,
    export_codebase_ast_json,
)
from src.adapters.ast_diff_engine import AstDiffEngine

CODE_EXTENSIONS = {
    ".ts", ".tsx", ".js", ".jsx", ".py", ".go", ".rs", ".java",
    ".cs", ".php", ".rb", ".sql", ".sh", ".tsp", ".md",
}

@dataclass
class IndexCodebaseRequest:
    root_path: str = "."
    force: bool = False
    ignore_patterns: list[str] = field(default_factory=list)

@dataclass
class IndexCodebaseResult:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0
    total_files: int = 0
    ast_index_path: str = ".jev/ast_index"
    tree_json_path: str = ".jev/structure_tree.json"
    index_json_path: str = ".jev/structure_index.json"
    ast_json_path: str = ".jev/structure_ast.json"
    codebase_ast_path: str = ".jev/codebase_ast.json"
    ast_diff_path: str = ".jev/ast_diff.json"
    previous_registry_path: str | None = None
    diff_summary: dict = field(default_factory=dict)
    duration_ms: float = 0.0


class IndexCodebaseUseCase:
    def __init__(
        self,
        file_system: IFileSystem,
        ast_parser: IASTCodeParser,
        storage: IASTMarkdownStorage,
    ):
        self._fs = file_system
        self._ast = ast_parser
        self._storage = storage

    def execute(self, request: IndexCodebaseRequest) -> IndexCodebaseResult:
        t_start = time.perf_counter()
        abs_root = os.path.abspath(request.root_path)

        existing_manifest = self._storage.load_index_manifest()
        current_files = self._fs.list_files(request.root_path, request.ignore_patterns)

        added: list[str] = []
        updated: list[str] = []
        deleted: list[str] = []
        unchanged_count = 0

        new_manifest: dict[str, ASTFileIndex] = {}
        current_set = set(current_files)

        # Detect deleted files
        for old_path in existing_manifest.keys():
            if old_path not in current_set:
                deleted.append(old_path)

        # Filter files needing processing vs unchanged
        files_to_process: list[tuple[str, str, float, ASTFileIndex | None]] = []
        for rel_path in current_files:
            abs_path = os.path.join(abs_root, rel_path)
            try:
                curr_hash = self._fs.compute_hash(abs_path)
                curr_mtime = self._fs.get_mtime(abs_path)
            except Exception:
                continue

            prev = existing_manifest.get(rel_path)
            if not request.force and prev and prev.content_hash == curr_hash:
                unchanged_count += 1
                new_manifest[rel_path] = prev
            else:
                files_to_process.append((rel_path, curr_hash, curr_mtime, prev))

        # Helper for concurrent processing
        def _process_single_file(item: tuple[str, str, float, ASTFileIndex | None]) -> tuple[str, ASTFileIndex | None, str]:
            rel_p, c_hash, c_mtime, prev_idx = item
            full_p = os.path.join(abs_root, rel_p)
            ext = os.path.splitext(rel_p)[1].lower()

            try:
                content = self._fs.read_text(full_p)
                # Only run full AST parsing on code files
                if ext in CODE_EXTENSIONS:
                    outline = self._ast.parse_outline(rel_p, content)
                else:
                    outline = self._ast.parse_outline(rel_p, "")

                md_content = outline_to_markdown(outline, rel_p)
                self._storage.save_ast_markdown(rel_p, md_content)

                md_rel = f"{rel_p}.md"
                idx = ASTFileIndex(
                    relative_path=rel_p,
                    md_relative_path=md_rel,
                    content_hash=c_hash,
                    mtime=c_mtime,
                    outline=outline,
                )
                action = "updated" if prev_idx else "added"
                return (rel_p, idx, action)
            except Exception:
                return (rel_p, prev_idx, "error")

        if files_to_process:
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
                results = list(executor.map(_process_single_file, files_to_process))

            for rel_p, idx, action in results:
                if idx:
                    new_manifest[rel_p] = idx
                    if action == "added":
                        added.append(rel_p)
                    elif action == "updated":
                        updated.append(rel_p)

        # Directories in .jev
        jev_dir = Path(abs_root) / ".jev"
        jev_dir.mkdir(parents=True, exist_ok=True)
        history_dir = jev_dir / "history"
        history_dir.mkdir(parents=True, exist_ok=True)
        diffs_dir = jev_dir / "diffs"
        diffs_dir.mkdir(parents=True, exist_ok=True)

        prev_registry_path: str | None = None
        prev_version_tag: str | None = None

        # Archive previous registry if it exists
        if existing_manifest:
            prev_ts = time.strftime("%Y%m%d_%H%M%S")
            prev_file = history_dir / f"ast_manifest_{prev_ts}.json"
            prev_latest = jev_dir / "ast_manifest.prev.json"

            raw_existing = {}
            for r_p, idx in existing_manifest.items():
                raw_existing[r_p] = {
                    "relative_path": idx.relative_path,
                    "md_relative_path": idx.md_relative_path,
                    "content_hash": idx.content_hash,
                    "mtime": idx.mtime,
                    "outline": {
                        "file_path": idx.outline.file_path,
                        "classes": idx.outline.classes,
                        "functions": idx.outline.functions,
                        "schemas": idx.outline.schemas,
                        "test_cases": idx.outline.test_cases,
                        "imports": idx.outline.imports,
                        "total_lines": idx.outline.total_lines,
                        "docstring": idx.outline.docstring,
                    }
                }
            manifest_json_str = json.dumps(raw_existing, indent=2)
            prev_file.write_text(manifest_json_str, encoding="utf-8")
            prev_latest.write_text(manifest_json_str, encoding="utf-8")
            prev_registry_path = str(prev_file)
            prev_version_tag = prev_ts

        # Compute AST Diff
        diff_res = AstDiffEngine.compute_diff(
            existing_manifest,
            new_manifest,
            previous_version=prev_version_tag,
        )

        diff_path = jev_dir / "ast_diff.json"
        diff_history_path = diffs_dir / f"ast_diff_{diff_res.current_version}.json"
        diff_payload = diff_res.to_dict()
        diff_json_str = json.dumps(diff_payload, indent=2)
        diff_path.write_text(diff_json_str, encoding="utf-8")
        diff_history_path.write_text(diff_json_str, encoding="utf-8")

        # Save manifest
        self._storage.save_index_manifest(new_manifest)

        tree_path = jev_dir / "structure_tree.json"
        index_path = jev_dir / "structure_index.json"
        ast_path = jev_dir / "structure_ast.json"
        codebase_ast_path = jev_dir / "codebase_ast.json"

        tree_data = export_structure_tree(request.root_path, current_files)
        tree_path.write_text(json.dumps(tree_data, indent=2), encoding="utf-8")

        index_data = export_structure_index(request.root_path, current_files)
        index_path.write_text(json.dumps(index_data, indent=2), encoding="utf-8")

        ast_data = export_ast_semantic_map(new_manifest)
        ast_path.write_text(json.dumps(ast_data, indent=2), encoding="utf-8")

        codebase_ast_data = export_codebase_ast_json(new_manifest, request.root_path)
        codebase_ast_path.write_text(json.dumps(codebase_ast_data, indent=2), encoding="utf-8")

        # If syncing zipfy dataset
        zipfy_data_dir = Path("/home/dev-env/opencode-jev-tools/src/data/zipfy")
        if zipfy_data_dir.exists() and ("zipfy" in abs_root.lower() or abs_root == os.path.abspath(".")):
            try:
                (zipfy_data_dir / "structure_tree.json").write_text(json.dumps(tree_data, indent=2), encoding="utf-8")
                (zipfy_data_dir / "structure_index.json").write_text(json.dumps(index_data, indent=2), encoding="utf-8")
                (zipfy_data_dir / "structure_ast.json").write_text(json.dumps(ast_data, indent=2), encoding="utf-8")
                (zipfy_data_dir / "codebase_ast.json").write_text(json.dumps(codebase_ast_data, indent=2), encoding="utf-8")
                (zipfy_data_dir / "ast_diff.json").write_text(diff_json_str, encoding="utf-8")
            except Exception:
                pass

        duration = round((time.perf_counter() - t_start) * 1000, 2)
        return IndexCodebaseResult(
            added=added,
            updated=updated,
            deleted=deleted,
            unchanged=unchanged_count,
            total_files=len(current_files),
            ast_index_path=str(getattr(self._storage, "index_dir", ".jev/ast_index")),
            tree_json_path=str(tree_path),
            index_json_path=str(index_path),
            ast_json_path=str(ast_path),
            codebase_ast_path=str(codebase_ast_path),
            ast_diff_path=str(diff_path),
            previous_registry_path=prev_registry_path,
            diff_summary=diff_res.summary,
            duration_ms=duration,
        )
