# src/domain/ports.py
from abc import ABC, abstractmethod
from dataclasses import dataclass
from src.domain.entities import (
    ModuleMetadata,
    ASTNodeOutline,
    ASTFileIndex,
    FileAstOutline,
    SchemaItem,
    DependencyItem,
    PinnedMemoryItem,
)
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
    def parse_outline(self, file_path: str, content: str) -> ASTNodeOutline:
        raise NotImplementedError

    @abstractmethod
    def extract_modules(self, file_path: str, content: str) -> list[ModuleMetadata]:
        raise NotImplementedError

    @abstractmethod
    def extract_spans(self, file_path: str, content: str) -> list[tuple[str, CodeSpan]]:
        raise NotImplementedError

class IASTMarkdownStorage(ABC):
    @abstractmethod
    def save_ast_markdown(self, relative_path: str, markdown_content: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def read_ast_markdown(self, path: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def load_index_manifest(self) -> dict[str, ASTFileIndex]:
        raise NotImplementedError

    @abstractmethod
    def save_index_manifest(self, manifest: dict[str, ASTFileIndex]) -> None:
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
    def list_files(self, root_path: str, ignore_patterns: list[str] | None = None) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def get_mtime(self, file_path: str) -> float:
        raise NotImplementedError

    @abstractmethod
    def compute_hash(self, file_path: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def apply_span_replacement(
        self,
        file_path: str,
        span: CodeSpan,
        replacement: str,
    ) -> None:
        raise NotImplementedError

class IAstNavigator(ABC):
    @abstractmethod
    def get_tree_overview(self, root_path: str, depth: int = 1) -> dict:
        """Returns depth-limited directory and file hierarchy overview."""
        raise NotImplementedError

    @abstractmethod
    def get_file_outline(self, file_path: str, root_path: str = ".") -> FileAstOutline:
        """Extracts schemas, exports, and imports from a specific file without code bodies."""
        raise NotImplementedError

    @abstractmethod
    def get_directory_outline(self, dir_path: str, root_path: str = ".") -> list[FileAstOutline]:
        """Extracts schemas and dependencies across all files in a directory."""
        raise NotImplementedError

    @abstractmethod
    def inspect_schema(self, file_path: str, schema_name: str, root_path: str = ".") -> dict:
        """Extracts exact declaration, fields, and types of a specific schema/type."""
        raise NotImplementedError

    @abstractmethod
    def find_dependencies(self, symbol_or_path: str, root_path: str = ".") -> dict:
        """Finds inbound and outbound dependencies for a given symbol or file."""
        raise NotImplementedError

class IExplorationMemoryStore(ABC):
    @abstractmethod
    def push(self, session_id: str, item: PinnedMemoryItem) -> PinnedMemoryItem:
        """Saves a relevant file or schema to memory for the current exploration session."""
        raise NotImplementedError

    @abstractmethod
    def list_items(self, session_id: str) -> list[PinnedMemoryItem]:
        """Lists all items currently saved in memory for a session."""
        raise NotImplementedError

    @abstractmethod
    def remove(self, session_id: str, item_id_or_path: str) -> bool:
        """Removes an item from memory."""
        raise NotImplementedError

    @abstractmethod
    def clear(self, session_id: str) -> None:
        """Clears all saved items for a session."""
        raise NotImplementedError
