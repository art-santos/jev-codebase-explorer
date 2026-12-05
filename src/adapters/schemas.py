# src/adapters/schemas.py
from typing import Any, Union
from pydantic import BaseModel, Field

# 1. Index Codebase
class IndexCodebaseRequestDTO(BaseModel):
    root_path: str = "."
    force: bool = False
    ignore_patterns: list[str] = Field(default_factory=list)

class IndexCodebaseResponseDTO(BaseModel):
    added: list[str]
    updated: list[str]
    deleted: list[str]
    unchanged: int
    total_files: int
    ast_index_path: str
    tree_json_path: str = ""
    index_json_path: str = ""
    ast_json_path: str = ""
    codebase_ast_path: str = ""
    ast_diff_path: str = ""
    previous_registry_path: str | None = None
    diff_summary: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float

class AstDiffRequestDTO(BaseModel):
    root_path: str | None = None

# 2. Find
class FindRequestDTO(BaseModel):
    query: str
    top_k: int = 5
    root_path: str = "."

# 3. Expand
class ExpandRequestDTO(BaseModel):
    target_ids: Union[str, list[Union[str, dict[str, Any]]]]
    query: str | None = None
    root_path: str = "."

# 4. Output AST
class OutputASTRequestDTO(BaseModel):
    path: str
    root_path: str = "."

# 5. List Target Files (Classify)
class ListTargetFilesRequestDTO(BaseModel):
    NL: str
    CLASSIFY_BASED_ON: list[str]
    threshold: float = 0.60
    root_path: str = "."

class TargetFileModuleDTO(BaseModel):
    module: str
    SCHEMAS: list[str] = Field(default_factory=list)
    TEST_CASES: list[str] = Field(default_factory=list)

class TargetFilePathDTO(BaseModel):
    path: str
    probability: float
    internal_modules: list[TargetFileModuleDTO]

class ListTargetFilesResponseDTO(BaseModel):
    PATHS: list[TargetFilePathDTO]
    latency_ms: float

# 6. Summarize
class PositionCoordDTO(BaseModel):
    line: int
    col: int

class CodePosDTO(BaseModel):
    start: PositionCoordDTO
    end: PositionCoordDTO

class SummaryItemDTO(BaseModel):
    path: str
    module: str
    position: list[CodePosDTO]
    description: str
    dependencies: list[str]

class SummarizeRequestDTO(BaseModel):
    NL: str
    target_files: list[dict[str, Any]]
    min_probability: float = 0.90
    prompt_for_ai_gateway: str = "Read the files based on the context, output a summary of what they do"
    root_path: str = "."

class SummarizeResponseDTO(BaseModel):
    summaries: list[SummaryItemDTO]
    total_files_processed: int
    latency_ms: float

# 7. Bulk Edit
class BulkEditRequestDTO(BaseModel):
    files_to_edit: list[dict[str, Any]]
    dry_run: bool = False
    root_path: str = "."

class EditResultItemDTO(BaseModel):
    path: str
    status: str
    error: str | None = None

class BulkEditResponseDTO(BaseModel):
    success: bool
    modified_files: list[str]
    results: list[EditResultItemDTO]
    error: str | None = None
    duration_ms: float

# 8. AST Navigator & Memory
class NavTreeRequestDTO(BaseModel):
    root_path: str | None = None
    depth: int = 1

class NavOutlineRequestDTO(BaseModel):
    path: str
    root_path: str | None = None

class NavInspectRequestDTO(BaseModel):
    path: str
    schema_name: str
    root_path: str | None = None

class NavDepsRequestDTO(BaseModel):
    target: str
    root_path: str | None = None

class NavPushMemoryRequestDTO(BaseModel):
    path: str
    reason: str = ""
    schemas: list[str] = Field(default_factory=list)
    session_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)

class NavGetMemoryRequestDTO(BaseModel):
    session_id: str = "default"

class NavClearMemoryRequestDTO(BaseModel):
    session_id: str = "default"
