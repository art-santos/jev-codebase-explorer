# src/domain/__init__.py
from src.domain.value_objects import (
    CodeCoordinate,
    CodeSpan,
    ConfidenceScore,
    DependencyRef,
    PathNode,
)
from src.domain.entities import (
    ModuleMetadata,
    ClassifiedFile,
    ModuleSummary,
    EditOperation,
    EditTransaction,
    ASTNodeOutline,
    ASTFileIndex,
    ExplorationTreeNode,
)
from src.domain.ports import (
    RawCandidate,
    ICodeSearchEngine,
    ISemanticReranker,
    IASTCodeParser,
    IASTMarkdownStorage,
    IAIGateway,
    IDependencyResolver,
    IFileSystem,
)

__all__ = [
    "CodeCoordinate",
    "CodeSpan",
    "ConfidenceScore",
    "DependencyRef",
    "PathNode",
    "ModuleMetadata",
    "ClassifiedFile",
    "ModuleSummary",
    "EditOperation",
    "EditTransaction",
    "ASTNodeOutline",
    "ASTFileIndex",
    "ExplorationTreeNode",
    "RawCandidate",
    "ICodeSearchEngine",
    "ISemanticReranker",
    "IASTCodeParser",
    "IASTMarkdownStorage",
    "IAIGateway",
    "IDependencyResolver",
    "IFileSystem",
]
