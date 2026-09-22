# src/domain/entities.py
from dataclasses import dataclass, field
from src.domain.value_objects import CodeSpan

@dataclass
class ModuleMetadata:
    module: str
    schemas: list[str] = field(default_factory=list)
    test_cases: list[str] = field(default_factory=list)

@dataclass
class ClassifiedFile:
    path: str
    probability: float
    internal_modules: list[ModuleMetadata] = field(default_factory=list)

@dataclass
class ModuleSummary:
    path: str
    module: str
    position: list[CodeSpan]
    description: str
    dependencies: list[str] = field(default_factory=list)

@dataclass(frozen=True)
class EditOperation:
    file_path: str
    span: CodeSpan
    replace_with: str

@dataclass
class EditTransaction:
    operations: list[EditOperation]

    def validate_invariants(self) -> None:
        by_file: dict[str, list[EditOperation]] = {}
        for op in self.operations:
            by_file.setdefault(op.file_path, []).append(op)

        for file_path, ops in by_file.items():
            sorted_ops = sorted(
                ops,
                key=lambda o: (o.span.start.line, o.span.start.col),
            )
            for i in range(len(sorted_ops) - 1):
                cur, nxt = sorted_ops[i], sorted_ops[i + 1]
                cur_end = (cur.span.end.line, cur.span.end.col)
                nxt_start = (nxt.span.start.line, nxt.span.start.col)
                if cur_end > nxt_start:
                    raise ValueError(f"Overlapping edit spans detected in {file_path}")

@dataclass
class ASTNodeOutline:
    file_path: str
    classes: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)
    schemas: list[str] = field(default_factory=list)
    test_cases: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    exports: list[str] = field(default_factory=list)
    total_lines: int = 0
    docstring: str = ""

@dataclass
class ASTFileIndex:
    relative_path: str
    md_relative_path: str
    content_hash: str
    mtime: float
    outline: ASTNodeOutline

@dataclass
class ExplorationTreeNode:
    id: str
    name: str
    path: str
    is_directory: bool
    depth: int
    probability: float = 0.0
    children: list["ExplorationTreeNode"] = field(default_factory=list)
    summary: str = ""

@dataclass
class SchemaItem:
    name: str
    kind: str  # "struct", "interface", "type", "class", "model", "constant"
    signature: str
    line: int = 0
    is_exported: bool = True
    fields: list[str] = field(default_factory=list)

@dataclass
class DependencyItem:
    source: str
    imported_symbols: list[str] = field(default_factory=list)
    is_relative: bool = False
    line: int = 0

@dataclass
class FileAstOutline:
    path: str
    schemas: list[SchemaItem] = field(default_factory=list)
    dependencies: list[DependencyItem] = field(default_factory=list)
    exports: list[str] = field(default_factory=list)

@dataclass
class PinnedMemoryItem:
    id: str
    path: str
    reason: str = ""
    schemas: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    timestamp: float = 0.0

@dataclass
class ExplorationMemory:
    session_id: str = "default"
    items: list[PinnedMemoryItem] = field(default_factory=list)
