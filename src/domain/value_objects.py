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

@dataclass(frozen=True)
class PathNode:
    id: str
    path: str
    probability: float = 0.0
    is_directory: bool = False
    children_count: int = 0
