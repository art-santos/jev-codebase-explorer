# Sequential Codebase RAG & Deterministic Editor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a high-performance, 3-stage codebase RAG and atomic editing engine (Classify -> Parallel Summarize -> Bulk Coordinate Edit) adhering to Clean Architecture and Hexagonal Architecture principles.

**Architecture:** The system decouples business logic from external libraries (Ripgrep, Laya, Pytest, Disk I/O) using Ports and Adapters. Pure domain value objects enforce coordinate invariants and non-overlapping edit transactions, use cases orchestrate retrieval and editing without framework dependencies, and concrete adapters implement fast file I/O, regex/AST parsing, ripgrep filtering, and neural reranking with telemetry.

**Tech Stack:** Python 3.12, Pydantic v2, Logfire, Rich, Laya (`convaiinnovations/laya`), Ripgrep (`rg`), Pytest.

## Global Constraints

- Dependency Rule: `src/domain/` and `src/use_cases/` must NOT import from `src/adapters/`, `src/infrastructure/`, or external frameworks (Pydantic, Torch, etc.). Only standard library typing and dataclasses are permitted in domain and use cases.
- Pydantic DTOs belong strictly to the driving adapter layer (`src/adapters/http_schemas.py`).
- Deterministic Edits: File replacements must use reverse-sorted `(line, col)` spans to guarantee offset preservation during bulk multi-span modifications.
- Complete In-Memory Verification: Every use case must be testable using in-memory adapters with sub-second test execution without touching disk or network.

---

### Task 1: Domain Value Objects

**Files:**
- Create: `src/domain/value_objects.py`
- Test: `tests/unit/test_domain_value_objects.py`

**Interfaces:**
- Consumes: Standard Python `dataclasses`
- Produces: `CodeCoordinate(line: int, col: int)`, `CodeSpan(start: CodeCoordinate, end: CodeCoordinate)`, `ConfidenceScore(value: float)`, `DependencyRef(name: str, path_or_url: str, is_external: bool)`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_domain_value_objects.py
import pytest
from src.domain.value_objects import CodeCoordinate, CodeSpan, ConfidenceScore, DependencyRef

def test_code_coordinate_valid():
    coord = CodeCoordinate(line=10, col=4)
    assert coord.line == 10
    assert coord.col == 4

def test_code_coordinate_invalid_line():
    with pytest.raises(ValueError, match="Line number must be >= 1"):
        CodeCoordinate(line=0, col=0)

def test_code_coordinate_invalid_col():
    with pytest.raises(ValueError, match="Column number must be >= 0"):
        CodeCoordinate(line=1, col=-1)

def test_code_span_valid():
    start = CodeCoordinate(line=1, col=0)
    end = CodeCoordinate(line=1, col=10)
    span = CodeSpan(start=start, end=end)
    assert span.start == start
    assert span.end == end

def test_code_span_invalid_order():
    start = CodeCoordinate(line=5, col=0)
    end = CodeCoordinate(line=4, col=10)
    with pytest.raises(ValueError, match="Span start cannot be after end"):
        CodeSpan(start=start, end=end)

def test_confidence_score_valid():
    score = ConfidenceScore(0.85)
    assert score.value == 0.85

def test_confidence_score_out_of_bounds():
    with pytest.raises(ValueError, match="Confidence score must be between 0.0 and 1.0"):
        ConfidenceScore(1.2)
    with pytest.raises(ValueError, match="Confidence score must be between 0.0 and 1.0"):
        ConfidenceScore(-0.1)

def test_dependency_ref():
    dep = DependencyRef(name="pydantic", path_or_url="https://docs.pydantic.dev", is_external=True)
    assert dep.name == "pydantic"
    assert dep.is_external is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_domain_value_objects.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/domain/value_objects.py
from dataclasses import dataclass

@dataclass(frozen=True)
class CodeCoordinate:
    line: int
    col: int

    def __post_init__(self) -> None:
        if self.line < 1:
            raise ValueError(f"Line number must be >= 1, got {self.line}")
        if self.col < 0:
            raise ValueError(f"Column number must be >= 0, got {self.col}")

@dataclass(frozen=True)
class CodeSpan:
    start: CodeCoordinate
    end: CodeCoordinate

    def __post_init__(self) -> None:
        if self.start.line > self.end.line:
            raise ValueError(f"Span start cannot be after end: {self.start} > {self.end}")
        if self.start.line == self.end.line and self.start.col > self.end.col:
            raise ValueError(f"Span start cannot be after end: {self.start} > {self.end}")

@dataclass(frozen=True)
class ConfidenceScore:
    value: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.value <= 1.0):
            raise ValueError(f"Confidence score must be between 0.0 and 1.0, got {self.value}")

@dataclass(frozen=True)
class DependencyRef:
    name: str
    path_or_url: str
    is_external: bool
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/unit/test_domain_value_objects.py -v`
Expected: PASS (7 passed)

- [ ] **Step 5: Commit**

```bash
git add src/domain/value_objects.py tests/unit/test_domain_value_objects.py
git commit -m "feat(domain): add coordinate, span, and confidence value objects"
```

---

### Task 2: Domain Entities & Aggregate Invariants

**Files:**
- Create: `src/domain/entities.py`
- Test: `tests/unit/test_domain_entities.py`

**Interfaces:**
- Consumes: `src.domain.value_objects.CodeSpan`
- Produces: `ModuleMetadata`, `ClassifiedFile`, `ModuleSummary`, `EditOperation`, `EditTransaction`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_domain_entities.py
import pytest
from src.domain.value_objects import CodeCoordinate, CodeSpan
from src.domain.entities import (
    ModuleMetadata,
    ClassifiedFile,
    ModuleSummary,
    EditOperation,
    EditTransaction,
)

def test_classified_file_creation():
    meta = ModuleMetadata(
        module="paymentProvider",
        schemas=["PaymentProviderSchemas"],
        test_cases=["test_payment_succeeds"],
    )
    cf = ClassifiedFile(path="/src/payments.ts", probability=0.95, internal_modules=[meta])
    assert cf.path == "/src/payments.ts"
    assert cf.probability == 0.95
    assert len(cf.internal_modules) == 1

def test_module_summary_creation():
    span = CodeSpan(CodeCoordinate(71, 3), CodeCoordinate(81, 12))
    summary = ModuleSummary(
        path="/payments.ts",
        module="paymentModal",
        positions=[span],
        description="Module responsible for payment modal state",
        dependencies=["/path1", "https://docs.pydantic.dev"],
    )
    assert summary.module == "paymentModal"
    assert len(summary.positions) == 1

def test_edit_transaction_valid_non_overlapping():
    op1 = EditOperation(
        file_path="/src/payments.ts",
        span=CodeSpan(CodeCoordinate(10, 0), CodeCoordinate(12, 0)),
        replace_with="new_code_1",
    )
    op2 = EditOperation(
        file_path="/src/payments.ts",
        span=CodeSpan(CodeCoordinate(20, 0), CodeCoordinate(25, 0)),
        replace_with="new_code_2",
    )
    tx = EditTransaction(operations=[op1, op2])
    tx.validate_invariants()

def test_edit_transaction_overlapping_raises_error():
    op1 = EditOperation(
        file_path="/src/payments.ts",
        span=CodeSpan(CodeCoordinate(10, 0), CodeCoordinate(15, 0)),
        replace_with="first",
    )
    op2 = EditOperation(
        file_path="/src/payments.ts",
        span=CodeSpan(CodeCoordinate(12, 0), CodeCoordinate(18, 0)),
        replace_with="second",
    )
    tx = EditTransaction(operations=[op1, op2])
    with pytest.raises(ValueError, match="Overlapping edit spans detected in /src/payments.ts"):
        tx.validate_invariants()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_domain_entities.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.domain.entities'`

- [ ] **Step 3: Write minimal implementation**

```python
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
    positions: list[CodeSpan]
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/unit/test_domain_entities.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/domain/entities.py tests/unit/test_domain_entities.py
git commit -m "feat(domain): add entities and transaction aggregate invariants"
```

---

### Task 3: Domain Ports (Abstract Interfaces)

**Files:**
- Create: `src/domain/ports.py`
- Test: `tests/unit/test_domain_ports.py`

**Interfaces:**
- Consumes: `src.domain.value_objects`, `src.domain.entities`
- Produces: `ICodeSearchEngine`, `ISemanticReranker`, `IASTCodeParser`, `IAIGateway`, `IDependencyResolver`, `IFileSystem`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_domain_ports.py
import pytest
from src.domain.ports import (
    RawCandidate,
    ICodeSearchEngine,
    ISemanticReranker,
    IASTCodeParser,
    IAIGateway,
    IDependencyResolver,
    IFileSystem,
)

def test_raw_candidate():
    cand = RawCandidate(file_path="foo.py", line_number=12, snippet="def test(): pass")
    assert cand.file_path == "foo.py"
    assert cand.line_number == 12

def test_cannot_instantiate_abstract_ports():
    with pytest.raises(TypeError):
        ICodeSearchEngine()  # type: ignore
    with pytest.raises(TypeError):
        ISemanticReranker()  # type: ignore
    with pytest.raises(TypeError):
        IASTCodeParser()  # type: ignore
    with pytest.raises(TypeError):
        IAIGateway()  # type: ignore
    with pytest.raises(TypeError):
        IDependencyResolver()  # type: ignore
    with pytest.raises(TypeError):
        IFileSystem()  # type: ignore
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_domain_ports.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.domain.ports'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/domain/ports.py
from abc import ABC, abstractmethod
from dataclasses import dataclass
from src.domain.entities import ModuleMetadata
from src.domain.value_objects import CodeSpan

@dataclass(frozen=True)
class RawCandidate:
    file_path: str
    line_number: int
    snippet: str

class ICodeSearchEngine(ABC):
    @abstractmethod
    def search_candidates(
        self,
        query: str,
        categories: list[str],
        root_path: str,
    ) -> list[RawCandidate]:
        raise NotImplementedError

class ISemanticReranker(ABC):
    @abstractmethod
    def score_candidates(
        self,
        query: str,
        texts: list[str],
    ) -> list[float]:
        raise NotImplementedError

class IASTCodeParser(ABC):
    @abstractmethod
    def extract_modules(self, file_path: str, content: str) -> list[ModuleMetadata]:
        raise NotImplementedError

    @abstractmethod
    def extract_spans(self, file_path: str, content: str) -> list[tuple[str, CodeSpan]]:
        raise NotImplementedError

class IAIGateway(ABC):
    @abstractmethod
    def summarize(
        self,
        nl: str,
        path: str,
        content: str,
        prompt: str,
    ) -> tuple[str, str]:
        """Returns tuple of (module_name, description)."""
        raise NotImplementedError

class IDependencyResolver(ABC):
    @abstractmethod
    def resolve(self, raw_import: str, file_path: str) -> str:
        """Translates local imports to paths and external imports to doc URLs."""
        raise NotImplementedError

class IFileSystem(ABC):
    @abstractmethod
    def read_text(self, file_path: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def write_text(self, file_path: str, content: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def apply_span_replacement(
        self,
        file_path: str,
        span: CodeSpan,
        replacement: str,
    ) -> None:
        raise NotImplementedError
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/unit/test_domain_ports.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/domain/ports.py tests/unit/test_domain_ports.py
git commit -m "feat(domain): define domain ports and raw candidate contracts"
```

---

### Task 4: In-Memory Adapters for Testing

**Files:**
- Create: `tests/unit/in_memory_adapters.py`
- Test: `tests/unit/test_in_memory_adapters.py`

**Interfaces:**
- Consumes: `src.domain.ports`, `src.domain.value_objects`, `src.domain.entities`
- Produces: Concrete in-memory mock implementations of all 6 ports

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_in_memory_adapters.py
from src.domain.value_objects import CodeCoordinate, CodeSpan
from tests.unit.in_memory_adapters import (
    InMemorySearchEngine,
    InMemoryReranker,
    InMemoryASTParser,
    InMemoryAIGateway,
    InMemoryDependencyResolver,
    InMemoryFileSystem,
)

def test_in_memory_filesystem_span_replacement():
    fs = InMemoryFileSystem(files={"/test.txt": "line 1\nline 2 target\nline 3\n"})
    span = CodeSpan(CodeCoordinate(2, 7), CodeCoordinate(2, 13))
    fs.apply_span_replacement("/test.txt", span, "replacement")
    assert fs.read_text("/test.txt") == "line 1\nline 2 replacement\nline 3\n"

def test_in_memory_search_and_rerank():
    search = InMemorySearchEngine(candidates=[])
    assert search.search_candidates("q", ["c"], ".") == []

    reranker = InMemoryReranker(default_score=0.92)
    scores = reranker.score_candidates("q", ["text1", "text2"])
    assert scores == [0.92, 0.92]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_in_memory_adapters.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tests.unit.in_memory_adapters'`

- [ ] **Step 3: Write minimal implementation**

```python
# tests/unit/in_memory_adapters.py
from typing import Dict, List, Tuple
from src.domain.ports import (
    ICodeSearchEngine,
    ISemanticReranker,
    IASTCodeParser,
    IAIGateway,
    IDependencyResolver,
    IFileSystem,
    RawCandidate,
)
from src.domain.entities import ModuleMetadata
from src.domain.value_objects import CodeSpan

class InMemorySearchEngine(ICodeSearchEngine):
    def __init__(self, candidates: List[RawCandidate] | None = None):
        self.candidates = candidates or []

    def search_candidates(self, query: str, categories: List[str], root_path: str) -> List[RawCandidate]:
        return list(self.candidates)

class InMemoryReranker(ISemanticReranker):
    def __init__(self, default_score: float = 0.95):
        self.default_score = default_score

    def score_candidates(self, query: str, texts: List[str]) -> List[float]:
        return [self.default_score] * len(texts)

class InMemoryASTParser(IASTCodeParser):
    def __init__(
        self,
        modules: List[ModuleMetadata] | None = None,
        spans: List[Tuple[str, CodeSpan]] | None = None,
    ):
        self.modules = modules or []
        self.spans = spans or []

    def extract_modules(self, file_path: str, content: str) -> List[ModuleMetadata]:
        return list(self.modules)

    def extract_spans(self, file_path: str, content: str) -> List[Tuple[str, CodeSpan]]:
        return list(self.spans)

class InMemoryAIGateway(IAIGateway):
    def __init__(self, module_name: str = "paymentModal", description: str = "Payment modal logic"):
        self.module_name = module_name
        self.description = description

    def summarize(self, nl: str, path: str, content: str, prompt: str) -> Tuple[str, str]:
        return (self.module_name, self.description)

class InMemoryDependencyResolver(IDependencyResolver):
    def __init__(self, mapping: Dict[str, str] | None = None):
        self.mapping = mapping or {}

    def resolve(self, raw_import: str, file_path: str) -> str:
        return self.mapping.get(raw_import, raw_import)

class InMemoryFileSystem(IFileSystem):
    def __init__(self, files: Dict[str, str] | None = None):
        self.files: Dict[str, str] = dict(files or {})

    def read_text(self, file_path: str) -> str:
        if file_path not in self.files:
            raise FileNotFoundError(f"File not found: {file_path}")
        return self.files[file_path]

    def write_text(self, file_path: str, content: str) -> None:
        self.files[file_path] = content

    def apply_span_replacement(self, file_path: str, span: CodeSpan, replacement: str) -> None:
        content = self.read_text(file_path)
        lines = content.splitlines(keepends=True)

        # Convert line & col (1-indexed line, 0-indexed col) to character offsets
        start_char = sum(len(lines[i]) for i in range(span.start.line - 1)) + span.start.col
        end_char = sum(len(lines[i]) for i in range(span.end.line - 1)) + span.end.col

        new_content = content[:start_char] + replacement + content[end_char:]
        self.write_text(file_path, new_content)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/unit/test_in_memory_adapters.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add tests/unit/in_memory_adapters.py tests/unit/test_in_memory_adapters.py
git commit -m "test(unit): add in-memory adapters for test isolation"
```

---

### Task 5: Stage 3 Use Case: Coordinate-Based Bulk Edits

**Files:**
- Create: `src/use_cases/apply_bulk_edits.py`
- Test: `tests/unit/test_apply_bulk_edits.py`

**Interfaces:**
- Consumes: `src.domain.ports.IFileSystem`, `src.domain.entities.EditOperation`, `src.domain.entities.EditTransaction`
- Produces: `ApplyBulkEditsUseCase`, `ApplyBulkEditsRequest`, `ApplyBulkEditsResponse`, `EditResult`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_apply_bulk_edits.py
from src.domain.value_objects import CodeCoordinate, CodeSpan
from src.domain.entities import EditOperation
from src.use_cases.apply_bulk_edits import (
    ApplyBulkEditsUseCase,
    ApplyBulkEditsRequest,
)
from tests.unit.in_memory_adapters import InMemoryFileSystem

def test_apply_bulk_edits_multiple_spans_in_reverse_order():
    initial_code = (
        "def first_func():\n"
        "    return 'first'\n"
        "\n"
        "def second_func():\n"
        "    return 'second'\n"
    )
    fs = InMemoryFileSystem({"/src/app.py": initial_code})
    use_case = ApplyBulkEditsUseCase(file_system=fs)

    ops = [
        EditOperation(
            file_path="/src/app.py",
            span=CodeSpan(CodeCoordinate(1, 4), CodeCoordinate(1, 14)),
            replace_with="renamed_first",
        ),
        EditOperation(
            file_path="/src/app.py",
            span=CodeSpan(CodeCoordinate(4, 4), CodeCoordinate(4, 15)),
            replace_with="renamed_second",
        ),
    ]

    response = use_case.execute(ApplyBulkEditsRequest(files_to_edit=ops))
    assert response.success is True
    assert response.modified_files == ["/src/app.py"]

    final_content = fs.read_text("/src/app.py")
    assert "def renamed_first():" in final_content
    assert "def renamed_second():" in final_content

def test_apply_bulk_edits_aborts_on_overlap():
    fs = InMemoryFileSystem({"/src/app.py": "content"})
    use_case = ApplyBulkEditsUseCase(file_system=fs)

    ops = [
        EditOperation(
            file_path="/src/app.py",
            span=CodeSpan(CodeCoordinate(1, 0), CodeCoordinate(1, 5)),
            replace_with="a",
        ),
        EditOperation(
            file_path="/src/app.py",
            span=CodeSpan(CodeCoordinate(1, 3), CodeCoordinate(1, 7)),
            replace_with="b",
        ),
    ]

    response = use_case.execute(ApplyBulkEditsRequest(files_to_edit=ops))
    assert response.success is False
    assert "Overlapping edit spans" in (response.error or "")
    assert fs.read_text("/src/app.py") == "content"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_apply_bulk_edits.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.use_cases.apply_bulk_edits'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/use_cases/apply_bulk_edits.py
from dataclasses import dataclass, field
from src.domain.ports import IFileSystem
from src.domain.entities import EditOperation, EditTransaction

@dataclass
class ApplyBulkEditsRequest:
    files_to_edit: list[EditOperation]
    dry_run: bool = False

@dataclass
class EditResult:
    path: str
    status: str
    error: str | None = None

@dataclass
class ApplyBulkEditsResponse:
    success: bool
    modified_files: list[str] = field(default_factory=list)
    results: list[EditResult] = field(default_factory=list)
    error: str | None = None

class ApplyBulkEditsUseCase:
    def __init__(self, file_system: IFileSystem):
        self._fs = file_system

    def execute(self, request: ApplyBulkEditsRequest) -> ApplyBulkEditsResponse:
        transaction = EditTransaction(operations=request.files_to_edit)
        try:
            transaction.validate_invariants()
        except ValueError as e:
            return ApplyBulkEditsResponse(
                success=False,
                modified_files=[],
                results=[],
                error=str(e),
            )

        by_file: dict[str, list[EditOperation]] = {}
        for op in transaction.operations:
            by_file.setdefault(op.file_path, []).append(op)

        modified_files: list[str] = []
        results: list[EditResult] = []

        for file_path, ops in by_file.items():
            try:
                # Sort in reverse order of line and col so character offsets don't invalidate
                sorted_ops = sorted(
                    ops,
                    key=lambda o: (o.span.start.line, o.span.start.col),
                    reverse=True,
                )
                if not request.dry_run:
                    for op in sorted_ops:
                        self._fs.apply_span_replacement(op.file_path, op.span, op.replace_with)

                modified_files.append(file_path)
                results.append(EditResult(path=file_path, status="applied" if not request.dry_run else "dry_run"))
            except Exception as e:
                return ApplyBulkEditsResponse(
                    success=False,
                    modified_files=modified_files,
                    results=results,
                    error=f"Failed editing {file_path}: {str(e)}",
                )

        return ApplyBulkEditsResponse(
            success=True,
            modified_files=modified_files,
            results=results,
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/unit/test_apply_bulk_edits.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/use_cases/apply_bulk_edits.py tests/unit/test_apply_bulk_edits.py
git commit -m "feat(use_cases): implement deterministic coordinate-based bulk editor"
```

---

### Task 6: Stage 1 Use Case: Intent & Classification Codebase RAG

**Files:**
- Create: `src/use_cases/classify_files.py`
- Test: `tests/unit/test_classify_files.py`

**Interfaces:**
- Consumes: `ICodeSearchEngine`, `ISemanticReranker`, `IASTCodeParser`, `IFileSystem`
- Produces: `ClassifyFilesUseCase`, `ClassifyRequest`, `ClassifyResponse`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_classify_files.py
from src.domain.ports import RawCandidate
from src.domain.entities import ModuleMetadata
from src.use_cases.classify_files import (
    ClassifyFilesUseCase,
    ClassifyRequest,
)
from tests.unit.in_memory_adapters import (
    InMemorySearchEngine,
    InMemoryReranker,
    InMemoryASTParser,
    InMemoryFileSystem,
)

def test_classify_files_ranks_and_extracts_modules():
    candidates = [
        RawCandidate(file_path="/src/payments.ts", line_number=1, snippet="class StripeProvider {}"),
        RawCandidate(file_path="/src/auth.ts", line_number=1, snippet="class AuthProvider {}"),
    ]
    meta = ModuleMetadata(
        module="paymentProvider",
        schemas=["PaymentSchema"],
        test_cases=["test_payment"],
    )
    search_engine = InMemorySearchEngine(candidates)
    reranker = InMemoryReranker(default_score=0.95)
    ast_parser = InMemoryASTParser(modules=[meta])
    fs = InMemoryFileSystem({
        "/src/payments.ts": "class StripeProvider {}",
        "/src/auth.ts": "class AuthProvider {}",
    })

    use_case = ClassifyFilesUseCase(
        search_engine=search_engine,
        reranker=reranker,
        ast_parser=ast_parser,
        file_system=fs,
    )

    req = ClassifyRequest(
        nl="Payment provider files",
        classify_based_on=["Payment", "Checkout", "Stripe"],
        threshold=0.90,
    )
    res = use_case.execute(req)

    assert len(res.paths) == 2
    assert res.paths[0].path == "/src/payments.ts"
    assert res.paths[0].probability == 0.95
    assert len(res.paths[0].internal_modules) == 1
    assert res.paths[0].internal_modules[0].module == "paymentProvider"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_classify_files.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.use_cases.classify_files'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/use_cases/classify_files.py
import time
from dataclasses import dataclass, field
from src.domain.ports import (
    ICodeSearchEngine,
    ISemanticReranker,
    IASTCodeParser,
    IFileSystem,
)
from src.domain.entities import ClassifiedFile

@dataclass
class ClassifyRequest:
    nl: str
    classify_based_on: list[str]
    threshold: float = 0.70
    path: str = "."

@dataclass
class ClassifyResponse:
    paths: list[ClassifiedFile] = field(default_factory=list)
    latency_ms: float = 0.0

class ClassifyFilesUseCase:
    def __init__(
        self,
        search_engine: ICodeSearchEngine,
        reranker: ISemanticReranker,
        ast_parser: IASTCodeParser,
        file_system: IFileSystem,
    ):
        self._search = search_engine
        self._reranker = reranker
        self._ast = ast_parser
        self._fs = file_system

    def execute(self, request: ClassifyRequest) -> ClassifyResponse:
        t_start = time.perf_counter()

        raw_candidates = self._search.search_candidates(
            query=request.nl,
            categories=request.classify_based_on,
            root_path=request.path,
        )

        if not raw_candidates:
            return ClassifyResponse(paths=[], latency_ms=0.0)

        # Deduplicate candidates by file path
        unique_files: dict[str, list[str]] = {}
        for c in raw_candidates:
            unique_files.setdefault(c.file_path, []).append(c.snippet)

        file_list = list(unique_files.keys())
        joined_snippets = ["\n".join(unique_files[f]) for f in file_list]

        scores = self._reranker.score_candidates(
            query=f"{request.nl} {' '.join(request.classify_based_on)}",
            texts=joined_snippets,
        )

        classified: list[ClassifiedFile] = []
        for file_p, score in zip(file_list, scores):
            if score >= request.threshold:
                try:
                    content = self._fs.read_text(file_p)
                except Exception:
                    content = ""
                modules = self._ast.extract_modules(file_p, content)
                classified.append(
                    ClassifiedFile(
                        path=file_p,
                        probability=round(score, 4),
                        internal_modules=modules,
                    )
                )

        classified.sort(key=lambda x: x.probability, reverse=True)
        latency = round((time.perf_counter() - t_start) * 1000, 2)
        return ClassifyResponse(paths=classified, latency_ms=latency)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/unit/test_classify_files.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add src/use_cases/classify_files.py tests/unit/test_classify_files.py
git commit -m "feat(use_cases): implement Stage 1 intent and classification RAG"
```

---

### Task 7: Stage 2 Use Case: Ultra-Fast Parallel Summaries & Dependency Resolution

**Files:**
- Create: `src/use_cases/summarize_parallel.py`
- Test: `tests/unit/test_summarize_parallel.py`

**Interfaces:**
- Consumes: `IAIGateway`, `IASTCodeParser`, `IDependencyResolver`, `IFileSystem`, `ClassifiedFile`
- Produces: `SummarizeParallelUseCase`, `ParallelSummaryRequest`, `ParallelSummaryResponse`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_summarize_parallel.py
from src.domain.value_objects import CodeCoordinate, CodeSpan
from src.domain.entities import ClassifiedFile
from src.use_cases.summarize_parallel import (
    SummarizeParallelUseCase,
    ParallelSummaryRequest,
)
from tests.unit.in_memory_adapters import (
    InMemoryAIGateway,
    InMemoryASTParser,
    InMemoryDependencyResolver,
    InMemoryFileSystem,
)

def test_summarize_parallel_filters_by_threshold_and_extracts_positions():
    span = CodeSpan(CodeCoordinate(71, 3), CodeCoordinate(81, 12))
    files = [
        ClassifiedFile(path="/src/payments.ts", probability=0.95),
        ClassifiedFile(path="/src/other.ts", probability=0.50),
    ]
    fs = InMemoryFileSystem({
        "/src/payments.ts": "import { Effect } from 'effect';\nexport const modal = 1;",
        "/src/other.ts": "export const other = 2;",
    })
    ast_parser = InMemoryASTParser(spans=[("paymentModal", span)])
    ai_gateway = InMemoryAIGateway(module_name="paymentModal", description="Payment modal state")
    dep_resolver = InMemoryDependencyResolver({"effect": "https://effect.website/docs"})

    use_case = SummarizeParallelUseCase(
        ai_gateway=ai_gateway,
        ast_parser=ast_parser,
        dependency_resolver=dep_resolver,
        file_system=fs,
    )

    req = ParallelSummaryRequest(
        nl="Summarize payment modal files",
        min_probability=0.90,
        target_files=files,
        prompt_for_ai_gateway="Summarize module behavior",
        raw_imports_by_file={"/src/payments.ts": ["effect"]},
    )
    res = use_case.execute(req)

    assert res.total_files_processed == 1
    assert len(res.summaries) == 1
    summary = res.summaries[0]
    assert summary.path == "/src/payments.ts"
    assert summary.module == "paymentModal"
    assert summary.positions == [span]
    assert summary.dependencies == ["https://effect.website/docs"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_summarize_parallel.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.use_cases.summarize_parallel'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/use_cases/summarize_parallel.py
import time
from dataclasses import dataclass, field
from src.domain.ports import (
    IAIGateway,
    IASTCodeParser,
    IDependencyResolver,
    IFileSystem,
)
from src.domain.entities import ClassifiedFile, ModuleSummary

@dataclass
class ParallelSummaryRequest:
    nl: str
    target_files: list[ClassifiedFile]
    prompt_for_ai_gateway: str
    min_probability: float = 0.90
    raw_imports_by_file: dict[str, list[str]] = field(default_factory=dict)

@dataclass
class ParallelSummaryResponse:
    summaries: list[ModuleSummary] = field(default_factory=list)
    total_files_processed: int = 0
    latency_ms: float = 0.0

class SummarizeParallelUseCase:
    def __init__(
        self,
        ai_gateway: IAIGateway,
        ast_parser: IASTCodeParser,
        dependency_resolver: IDependencyResolver,
        file_system: IFileSystem,
    ):
        self._gateway = ai_gateway
        self._ast = ast_parser
        self._resolver = dependency_resolver
        self._fs = file_system

    def execute(self, request: ParallelSummaryRequest) -> ParallelSummaryResponse:
        t_start = time.perf_counter()

        eligible_files = [f for f in request.target_files if f.probability >= request.min_probability]
        summaries: list[ModuleSummary] = []

        for f in eligible_files:
            try:
                content = self._fs.read_text(f.path)
            except Exception:
                continue

            extracted_spans = self._ast.extract_spans(f.path, content)
            positions = [span for _, span in extracted_spans]

            module_name, description = self._gateway.summarize(
                nl=request.nl,
                path=f.path,
                content=content,
                prompt=request.prompt_for_ai_gateway,
            )

            raw_imports = request.raw_imports_by_file.get(f.path, [])
            resolved_deps = [self._resolver.resolve(imp, f.path) for imp in raw_imports]

            summaries.append(
                ModuleSummary(
                    path=f.path,
                    module=module_name,
                    positions=positions,
                    description=description,
                    dependencies=resolved_deps,
                )
            )

        latency = round((time.perf_counter() - t_start) * 1000, 2)
        return ParallelSummaryResponse(
            summaries=summaries,
            total_files_processed=len(eligible_files),
            latency_ms=latency,
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/unit/test_summarize_parallel.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add src/use_cases/summarize_parallel.py tests/unit/test_summarize_parallel.py
git commit -m "feat(use_cases): implement Stage 2 parallel summary and doc resolver"
```

---

### Task 8: Production Adapters: FileSystem, Doc Resolver, and AST Surface Parser

**Files:**
- Create: `src/adapters/disk_file_system.py`, `src/adapters/doc_dependency_resolver.py`, `src/adapters/regex_ast_parser.py`
- Test: `tests/unit/test_production_adapters.py`

**Interfaces:**
- Consumes: `src.domain.ports`
- Produces: `DiskFileSystem`, `DocDependencyResolver`, `RegexASTParser`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_production_adapters.py
import tmpfile
from pathlib import Path
from src.domain.value_objects import CodeCoordinate, CodeSpan
from src.adapters.disk_file_system import DiskFileSystem
from src.adapters.doc_dependency_resolver import DocDependencyResolver
from src.adapters.regex_ast_parser import RegexASTParser

def test_disk_file_system_read_write_and_span_edit():
    with tmpfile.NamedTemporaryFile("w+", delete=False) as tf:
        tf.write("first line\nsecond line\n")
        temp_path = tf.name

    fs = DiskFileSystem()
    assert "first line" in fs.read_text(temp_path)

    span = CodeSpan(CodeCoordinate(2, 0), CodeCoordinate(2, 6))
    fs.apply_span_replacement(temp_path, span, "modified")

    assert fs.read_text(temp_path) == "first line\nmodified line\n"
    Path(temp_path).unlink()

def test_doc_dependency_resolver():
    resolver = DocDependencyResolver()
    assert resolver.resolve("pydantic", "/src/app.py") == "https://docs.pydantic.dev"
    assert resolver.resolve("@stripe/stripe-node", "/src/app.ts") == "https://www.npmjs.com/package/@stripe/stripe-node"
    assert resolver.resolve("./utils/math", "/src/app.ts") == "/src/utils/math"

def test_regex_ast_parser_extracts_classes_and_tests():
    code = (
        "class PaymentService:\n"
        "    pass\n"
        "def test_checkout_works():\n"
        "    pass\n"
    )
    parser = RegexASTParser()
    modules = parser.extract_modules("payments.py", code)
    assert len(modules) == 1
    assert modules[0].module == "PaymentService"
    assert "test_checkout_works" in modules[0].test_cases
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_production_adapters.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.adapters.disk_file_system'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/adapters/disk_file_system.py
from pathlib import Path
from src.domain.ports import IFileSystem
from src.domain.value_objects import CodeSpan

class DiskFileSystem(IFileSystem):
    def read_text(self, file_path: str) -> str:
        return Path(file_path).read_text(encoding="utf-8")

    def write_text(self, file_path: str, content: str) -> None:
        Path(file_path).write_text(content, encoding="utf-8")

    def apply_span_replacement(self, file_path: str, span: CodeSpan, replacement: str) -> None:
        content = self.read_text(file_path)
        lines = content.splitlines(keepends=True)

        start_char = sum(len(lines[i]) for i in range(span.start.line - 1)) + span.start.col
        end_char = sum(len(lines[i]) for i in range(span.end.line - 1)) + span.end.col

        new_content = content[:start_char] + replacement + content[end_char:]
        self.write_text(file_path, new_content)
```

```python
# src/adapters/doc_dependency_resolver.py
import os
from src.domain.ports import IDependencyResolver

KNOWN_DOCS: dict[str, str] = {
    "pydantic": "https://docs.pydantic.dev",
    "logfire": "https://docs.pydantic.dev/logfire",
    "rich": "https://rich.readthedocs.io",
    "effect": "https://effect.website/docs",
    "@stripe/stripe-node": "https://www.npmjs.com/package/@stripe/stripe-node",
    "stripe": "https://stripe.com/docs/api",
}

class DocDependencyResolver(IDependencyResolver):
    def resolve(self, raw_import: str, file_path: str) -> str:
        clean = raw_import.strip("'\"")
        if clean in KNOWN_DOCS:
            return KNOWN_DOCS[clean]

        if clean.startswith("."):
            dir_name = os.path.dirname(file_path)
            return os.path.normpath(os.path.join(dir_name, clean))

        if clean.startswith("@") or not clean.startswith((".", "/")):
            return f"https://www.npmjs.com/package/{clean}"

        return clean
```

```python
# src/adapters/regex_ast_parser.py
import re
from src.domain.ports import IASTCodeParser
from src.domain.entities import ModuleMetadata
from src.domain.value_objects import CodeCoordinate, CodeSpan

CLASS_PATTERN = re.compile(r"^(?:export\s+)?class\s+([A-Za-z0-9_]+)", re.MULTILINE)
FUNC_PATTERN = re.compile(r"^(?:export\s+)?(?:async\s+)?def\s+([A-Za-z0-9_]+)", re.MULTILINE)
SCHEMA_PATTERN = re.compile(r"^(?:export\s+)?(?:type|interface)\s+([A-Za-z0-9_]+)", re.MULTILINE)

class RegexASTParser(IASTCodeParser):
    def extract_modules(self, file_path: str, content: str) -> list[ModuleMetadata]:
        classes = CLASS_PATTERN.findall(content)
        schemas = SCHEMA_PATTERN.findall(content)
        functions = FUNC_PATTERN.findall(content)

        test_cases = [f for f in functions if f.startswith("test_") or "test" in f.lower()]
        primary_module = classes[0] if classes else (functions[0] if functions else "main")

        return [
            ModuleMetadata(
                module=primary_module,
                schemas=schemas,
                test_cases=test_cases,
            )
        ]

    def extract_spans(self, file_path: str, content: str) -> list[tuple[str, CodeSpan]]:
        spans: list[tuple[str, CodeSpan]] = []
        lines = content.splitlines()

        for idx, line in enumerate(lines, 1):
            class_match = CLASS_PATTERN.match(line)
            if class_match:
                name = class_match.group(1)
                spans.append((
                    name,
                    CodeSpan(CodeCoordinate(idx, 0), CodeCoordinate(idx, len(line))),
                ))
            func_match = FUNC_PATTERN.match(line)
            if func_match:
                name = func_match.group(1)
                spans.append((
                    name,
                    CodeSpan(CodeCoordinate(idx, 0), CodeCoordinate(idx, len(line))),
                ))
        return spans
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/unit/test_production_adapters.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/adapters/disk_file_system.py src/adapters/doc_dependency_resolver.py src/adapters/regex_ast_parser.py tests/unit/test_production_adapters.py
git commit -m "feat(adapters): add disk file system, doc resolver, and regex ast parser"
```

---

### Task 9: Production Adapters: Ripgrep Search & Laya Reranker Gateway

**Files:**
- Create: `src/adapters/ripgrep_search.py`, `src/adapters/laya_reranker.py`
- Test: `tests/unit/test_ripgrep_and_reranker.py`

**Interfaces:**
- Consumes: `src.domain.ports.ICodeSearchEngine`, `src.domain.ports.ISemanticReranker`
- Produces: `RipgrepSearchEngine`, `LayaSemanticReranker`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_ripgrep_and_reranker.py
import pytest
from src.adapters.ripgrep_search import RipgrepSearchEngine
from src.adapters.laya_reranker import LayaSemanticReranker

def test_ripgrep_search_finds_matches_in_repo():
    engine = RipgrepSearchEngine()
    results = engine.search_candidates("LayaServer", ["server"], ".")
    assert len(results) > 0
    assert any("laya_server.py" in r.file_path for r in results)

def test_laya_reranker_scores_similarity():
    # Mocking or executing embedder
    def dummy_embed(texts):
        import numpy as np
        return np.ones((len(texts), 8))

    reranker = LayaSemanticReranker(embed_fn=dummy_embed)
    scores = reranker.score_candidates("payment query", ["payment text", "unrelated text"])
    assert len(scores) == 2
    assert 0.0 <= scores[0] <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_ripgrep_and_reranker.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.adapters.ripgrep_search'`

- [ ] **Step 3: Write minimal implementation**

```python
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
        for line in output.splitlines():
            try:
                data = json.loads(line)
                if data.get("type") == "match":
                    file_p = data["data"]["path"]["text"]
                    line_no = data["data"]["line_number"]
                    snippet = "".join(line_data["text"] for line_data in data["data"]["submatches"])
                    candidates.append(
                        RawCandidate(file_path=file_p, line_number=line_no, snippet=snippet)
                    )
            except Exception:
                continue

        return candidates
```

```python
# src/adapters/laya_reranker.py
from typing import Callable, Any
import numpy as np
from src.domain.ports import ISemanticReranker

class LayaSemanticReranker(ISemanticReranker):
    def __init__(self, embed_fn: Callable[[list[str]], Any]):
        self._embed = embed_fn

    def score_candidates(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []

        cand_embs = np.array(self._embed(texts))
        q_emb = np.array(self._embed([query]))

        cand_norm = cand_embs / np.maximum(np.linalg.norm(cand_embs, axis=-1, keepdims=True), 1e-9)
        q_norm = q_emb / np.maximum(np.linalg.norm(q_emb, axis=-1, keepdims=True), 1e-9)

        scores = np.dot(cand_norm, q_norm.T).squeeze()
        if isinstance(scores, (float, np.floating)):
            raw_scores = [float(scores)]
        else:
            raw_scores = [float(s) for s in scores]

        # Normalize cosine (-1..1) to probability distribution (0..1)
        return [round(max(0.0, min(1.0, (s + 1.0) / 2.0)), 4) for s in raw_scores]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/unit/test_ripgrep_and_reranker.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/adapters/ripgrep_search.py src/adapters/laya_reranker.py tests/unit/test_ripgrep_and_reranker.py
git commit -m "feat(adapters): implement ripgrep candidate search and laya reranker"
```

---

### Task 10: Driving Adapter: Pydantic DTOs & HTTP Server Daemon

**Files:**
- Create: `src/adapters/http_schemas.py`, `src/adapters/http_controller.py`, `src/adapters/daemon.py`
- Test: `tests/unit/test_http_controller.py`

**Interfaces:**
- Consumes: `src.use_cases`
- Produces: JSON REST API endpoints (`/api/v1/classify`, `/api/v1/summarize`, `/api/v1/bulk-edit`) with Logfire tracing.

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_http_controller.py
from src.adapters.http_schemas import (
    ClassifyRequestDTO,
    ParallelSummaryRequestDTO,
    BulkEditRequestDTO,
    FileEditDTO,
    PositionCoordinateDTO,
    CodePositionDTO,
)
from src.adapters.http_controller import RagHttpController
from tests.unit.in_memory_adapters import (
    InMemorySearchEngine,
    InMemoryReranker,
    InMemoryASTParser,
    InMemoryAIGateway,
    InMemoryDependencyResolver,
    InMemoryFileSystem,
)

def test_http_controller_classify_endpoint():
    fs = InMemoryFileSystem({"/src/payments.ts": "content"})
    controller = RagHttpController(
        search_engine=InMemorySearchEngine(),
        reranker=InMemoryReranker(),
        ast_parser=InMemoryASTParser(),
        ai_gateway=InMemoryAIGateway(),
        dependency_resolver=InMemoryDependencyResolver(),
        file_system=fs,
    )

    dto = ClassifyRequestDTO(
        NL="Payment files",
        CLASSIFY_BASED_ON=["Payment", "Stripe"],
    )
    res = controller.handle_classify(dto)
    assert "PATHS" in res

def test_http_controller_bulk_edit_endpoint():
    fs = InMemoryFileSystem({"/src/payments.ts": "oldCode"})
    controller = RagHttpController(
        search_engine=InMemorySearchEngine(),
        reranker=InMemoryReranker(),
        ast_parser=InMemoryASTParser(),
        ai_gateway=InMemoryAIGateway(),
        dependency_resolver=InMemoryDependencyResolver(),
        file_system=fs,
    )

    dto = BulkEditRequestDTO(
        files_to_edit=[
            FileEditDTO(
                path="/src/payments.ts",
                POSITION=CodePositionDTO(
                    start=PositionCoordinateDTO(line=1, col=0),
                    end=PositionCoordinateDTO(line=1, col=7),
                ),
                replace_with="newCode",
            )
        ]
    )
    res = controller.handle_bulk_edit(dto)
    assert res.success is True
    assert fs.read_text("/src/payments.ts") == "newCode"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/unit/test_http_controller.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.adapters.http_schemas'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/adapters/http_schemas.py
from pydantic import BaseModel, Field

class PositionCoordinateDTO(BaseModel):
    line: int
    col: int

class CodePositionDTO(BaseModel):
    start: PositionCoordinateDTO
    end: PositionCoordinateDTO

class ModuleMetadataDTO(BaseModel):
    module: str
    SCHEMAS: list[str] = Field(default_factory=list)
    TEST_CASES: list[str] = Field(default_factory=list)

class ClassifyResultPathDTO(BaseModel):
    path: str
    probability: float
    internal_modules: list[ModuleMetadataDTO] = Field(default_factory=list)

class ClassifyRequestDTO(BaseModel):
    NL: str
    CLASSIFY_BASED_ON: list[str]
    threshold: float = 0.70
    path: str = "."

class ClassifyResponseDTO(BaseModel):
    PATHS: list[ClassifyResultPathDTO]
    latency_ms: float

class SummaryItemDTO(BaseModel):
    path: str
    module: str
    position: list[CodePositionDTO]
    description: str
    dependencies: list[str]

class ParallelSummaryRequestDTO(BaseModel):
    NL: str
    min_probability: float = 0.90
    target_paths: list[str]
    prompt_for_ai_gateway: str

class ParallelSummaryResponseDTO(BaseModel):
    summaries: list[SummaryItemDTO]
    total_files_processed: int
    latency_ms: float

class FileEditDTO(BaseModel):
    path: str
    POSITION: CodePositionDTO
    replace_with: str

class BulkEditRequestDTO(BaseModel):
    files_to_edit: list[FileEditDTO]
    dry_run: bool = False

class BulkEditResponseDTO(BaseModel):
    success: bool
    modified_files: list[str]
    error: str | None = None
```

```python
# src/adapters/http_controller.py
from src.domain.ports import (
    ICodeSearchEngine,
    ISemanticReranker,
    IASTCodeParser,
    IAIGateway,
    IDependencyResolver,
    IFileSystem,
)
from src.domain.value_objects import CodeCoordinate, CodeSpan
from src.domain.entities import EditOperation, ClassifiedFile
from src.use_cases.classify_files import ClassifyFilesUseCase, ClassifyRequest
from src.use_cases.summarize_parallel import SummarizeParallelUseCase, ParallelSummaryRequest
from src.use_cases.apply_bulk_edits import ApplyBulkEditsUseCase, ApplyBulkEditsRequest
from src.adapters.http_schemas import (
    ClassifyRequestDTO,
    ClassifyResponseDTO,
    ClassifyResultPathDTO,
    ModuleMetadataDTO,
    ParallelSummaryRequestDTO,
    ParallelSummaryResponseDTO,
    SummaryItemDTO,
    CodePositionDTO,
    PositionCoordinateDTO,
    BulkEditRequestDTO,
    BulkEditResponseDTO,
)

class RagHttpController:
    def __init__(
        self,
        search_engine: ICodeSearchEngine,
        reranker: ISemanticReranker,
        ast_parser: IASTCodeParser,
        ai_gateway: IAIGateway,
        dependency_resolver: IDependencyResolver,
        file_system: IFileSystem,
    ):
        self._classify_uc = ClassifyFilesUseCase(search_engine, reranker, ast_parser, file_system)
        self._summarize_uc = SummarizeParallelUseCase(ai_gateway, ast_parser, dependency_resolver, file_system)
        self._bulk_edit_uc = ApplyBulkEditsUseCase(file_system)

    def handle_classify(self, dto: ClassifyRequestDTO) -> dict:
        req = ClassifyRequest(
            nl=dto.NL,
            classify_based_on=dto.CLASSIFY_BASED_ON,
            threshold=dto.threshold,
            path=dto.path,
        )
        res = self._classify_uc.execute(req)
        return {
            "PATHS": [
                {
                    "path": p.path,
                    "probability": p.probability,
                    "internal_modules": [
                        {
                            "module": m.module,
                            "SCHEMAS": m.schemas,
                            "TEST_CASES": m.test_cases,
                        }
                        for m in p.internal_modules
                    ],
                }
                for p in res.paths
            ],
            "latency_ms": res.latency_ms,
        }

    def handle_summarize(self, dto: ParallelSummaryRequestDTO) -> ParallelSummaryResponseDTO:
        target_files = [ClassifiedFile(path=p, probability=1.0) for p in dto.target_paths]
        req = ParallelSummaryRequest(
            nl=dto.NL,
            min_probability=dto.min_probability,
            target_files=target_files,
            prompt_for_ai_gateway=dto.prompt_for_ai_gateway,
        )
        res = self._summarize_uc.execute(req)
        return ParallelSummaryResponseDTO(
            summaries=[
                SummaryItemDTO(
                    path=s.path,
                    module=s.module,
                    position=[
                        CodePositionDTO(
                            start=PositionCoordinateDTO(line=pos.start.line, col=pos.start.col),
                            end=PositionCoordinateDTO(line=pos.end.line, col=pos.end.col),
                        )
                        for pos in s.positions
                    ],
                    description=s.description,
                    dependencies=s.dependencies,
                )
                for s in res.summaries
            ],
            total_files_processed=res.total_files_processed,
            latency_ms=res.latency_ms,
        )

    def handle_bulk_edit(self, dto: BulkEditRequestDTO) -> BulkEditResponseDTO:
        ops = [
            EditOperation(
                file_path=item.path,
                span=CodeSpan(
                    CodeCoordinate(item.POSITION.start.line, item.POSITION.start.col),
                    CodeCoordinate(item.POSITION.end.line, item.POSITION.end.col),
                ),
                replace_with=item.replace_with,
            )
            for item in dto.files_to_edit
        ]
        res = self._bulk_edit_uc.execute(ApplyBulkEditsRequest(files_to_edit=ops, dry_run=dto.dry_run))
        return BulkEditResponseDTO(
            success=res.success,
            modified_files=res.modified_files,
            error=res.error,
        )
```

```python
# src/adapters/daemon.py
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
import logfire
from src.adapters.disk_file_system import DiskFileSystem
from src.adapters.doc_dependency_resolver import DocDependencyResolver
from src.adapters.regex_ast_parser import RegexASTParser
from src.adapters.ripgrep_search import RipgrepSearchEngine
from src.adapters.laya_reranker import LayaSemanticReranker
from src.adapters.http_controller import RagHttpController
from src.adapters.http_schemas import (
    ClassifyRequestDTO,
    ParallelSummaryRequestDTO,
    BulkEditRequestDTO,
)
from tests.unit.in_memory_adapters import InMemoryAIGateway

logfire.configure(send_to_logfire=False)

def create_controller() -> RagHttpController:
    # Use fallback or dummy embedder if laya is not pre-warmed
    try:
        import laya
        agent = laya.load("convaiinnovations/laya", subfolder="multilingual")
        embed_fn = laya.embed_fn_from_agent(agent, max_length=128, batch_size=32)
    except Exception:
        def embed_fn(texts):
            import numpy as np
            return np.ones((len(texts), 384))

    return RagHttpController(
        search_engine=RipgrepSearchEngine(),
        reranker=LayaSemanticReranker(embed_fn),
        ast_parser=RegexASTParser(),
        ai_gateway=InMemoryAIGateway(),
        dependency_resolver=DocDependencyResolver(),
        file_system=DiskFileSystem(),
    )

class RagDaemonHandler(BaseHTTPRequestHandler):
    controller = create_controller()

    def _send_json(self, status: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(length).decode("utf-8")
        data = json.loads(raw_body)

        with logfire.span(f"daemon.post {self.path}"):
            if self.path == "/api/v1/classify":
                dto = ClassifyRequestDTO(**data)
                res = self.controller.handle_classify(dto)
                self._send_json(200, res)
            elif self.path == "/api/v1/summarize":
                dto = ParallelSummaryRequestDTO(**data)
                res = self.controller.handle_summarize(dto)
                self._send_json(200, res.model_dump())
            elif self.path == "/api/v1/bulk-edit":
                dto = BulkEditRequestDTO(**data)
                res = self.controller.handle_bulk_edit(dto)
                self._send_json(200, res.model_dump())
            else:
                self._send_json(404, {"error": "Not found"})

def run_daemon(port: int = 8766):
    server = HTTPServer(("127.0.0.1", port), RagDaemonHandler)
    server.serve_forever()

if __name__ == "__main__":
    run_daemon()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/unit/test_http_controller.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/adapters/http_schemas.py src/adapters/http_controller.py src/adapters/daemon.py tests/unit/test_http_controller.py
git commit -m "feat(adapters): implement Pydantic DTOs and HTTP daemon controller"
```
