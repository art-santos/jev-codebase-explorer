# src/use_cases/bulk_edit.py
import os
import time
from dataclasses import dataclass, field
from src.domain.ports import IFileSystem, IASTCodeParser, IASTMarkdownStorage
from src.domain.value_objects import CodeCoordinate, CodeSpan
from src.domain.entities import EditOperation, EditTransaction, ASTFileIndex
from src.adapters.ast_md_storage import outline_to_markdown

@dataclass
class BulkEditFileItem:
    path: str
    position: CodeSpan
    replace_with: str

@dataclass
class EditItemResult:
    path: str
    status: str  # "applied", "failed", "dry_run"
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "status": self.status,
            "error": self.error,
        }

@dataclass
class BulkEditRequest:
    files_to_edit: list[dict]
    dry_run: bool = False
    root_path: str = "."

@dataclass
class BulkEditResponse:
    success: bool
    modified_files: list[str] = field(default_factory=list)
    results: list[EditItemResult] = field(default_factory=list)
    error: str | None = None
    duration_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "modified_files": self.modified_files,
            "results": [r.to_dict() for r in self.results],
            "error": self.error,
            "duration_ms": self.duration_ms,
        }


def parse_code_span(pos_data: dict | list) -> CodeSpan:
    """Flexible parser for POSITION data whether dict, list of dicts, or nested."""
    if isinstance(pos_data, list):
        if not pos_data:
            raise ValueError("Empty position list")
        pos_data = pos_data[0]

    start_data = pos_data.get("start", {})
    end_data = pos_data.get("end", {})

    start_line = int(start_data.get("line", 1))
    start_col = int(start_data.get("col", 0))
    end_line = int(end_data.get("line", start_line))
    end_col = int(end_data.get("col", start_col))

    return CodeSpan(
        start=CodeCoordinate(line=start_line, col=start_col),
        end=CodeCoordinate(line=end_line, col=end_col),
    )


class BulkEditUseCase:
    def __init__(
        self,
        file_system: IFileSystem,
        ast_parser: IASTCodeParser | None = None,
        storage: IASTMarkdownStorage | None = None,
    ):
        self._fs = file_system
        self._ast = ast_parser
        self._storage = storage

    def execute(self, request: BulkEditRequest) -> BulkEditResponse:
        t_start = time.perf_counter()
        abs_root = os.path.abspath(request.root_path)

        operations: list[EditOperation] = []
        raw_ops = request.files_to_edit

        # Parse and normalize operations
        for item in raw_ops:
            raw_path = item.get("path") or item.get("file") or ""
            pos_raw = item.get("POSITION") or item.get("position") or {}
            replace_with = item.get("replace_with", "")

            if not raw_path:
                return BulkEditResponse(
                    success=False,
                    error="Missing 'path' in edit operation",
                    duration_ms=round((time.perf_counter() - t_start) * 1000, 2),
                )

            clean_path = raw_path.lstrip("/\\")
            full_path = os.path.join(abs_root, clean_path)

            try:
                span = parse_code_span(pos_raw)
            except Exception as e:
                return BulkEditResponse(
                    success=False,
                    error=f"Invalid position for {raw_path}: {str(e)}",
                    duration_ms=round((time.perf_counter() - t_start) * 1000, 2),
                )

            operations.append(
                EditOperation(
                    file_path=full_path,
                    span=span,
                    replace_with=replace_with,
                )
            )

        # Validate non-overlapping transactions
        transaction = EditTransaction(operations)
        try:
            transaction.validate_invariants()
        except ValueError as e:
            return BulkEditResponse(
                success=False,
                error=str(e),
                duration_ms=round((time.perf_counter() - t_start) * 1000, 2),
            )

        # Group by file
        by_file: dict[str, list[EditOperation]] = {}
        for op in transaction.operations:
            by_file.setdefault(op.file_path, []).append(op)

        modified_files: list[str] = []
        results: list[EditItemResult] = []

        for full_p, ops in by_file.items():
            rel_p = os.path.relpath(full_p, abs_root)
            disp_path = f"/{rel_p}" if not rel_p.startswith("/") else rel_p

            try:
                # Apply in reverse coordinate order
                sorted_ops = sorted(
                    ops,
                    key=lambda o: (o.span.start.line, o.span.start.col),
                    reverse=True,
                )

                if not request.dry_run:
                    for op in sorted_ops:
                        self._fs.apply_span_replacement(op.file_path, op.span, op.replace_with)

                    # Update AST index if storage and parser are provided
                    if self._storage and self._ast:
                        try:
                            content = self._fs.read_text(full_p)
                            outline = self._ast.parse_outline(rel_p, content)
                            md_content = outline_to_markdown(outline, rel_p)
                            self._storage.save_ast_markdown(rel_p, md_content)
                        except Exception:
                            pass

                modified_files.append(disp_path)
                results.append(
                    EditItemResult(
                        path=disp_path,
                        status="applied" if not request.dry_run else "dry_run",
                    )
                )
            except Exception as e:
                return BulkEditResponse(
                    success=False,
                    modified_files=modified_files,
                    results=results,
                    error=f"Failed editing {disp_path}: {str(e)}",
                    duration_ms=round((time.perf_counter() - t_start) * 1000, 2),
                )

        duration = round((time.perf_counter() - t_start) * 1000, 2)
        return BulkEditResponse(
            success=True,
            modified_files=modified_files,
            results=results,
            duration_ms=duration,
        )
