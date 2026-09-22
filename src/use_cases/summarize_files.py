# src/use_cases/summarize_files.py
import concurrent.futures
import os
import time
from dataclasses import dataclass, field
from src.domain.ports import (
    IAIGateway,
    IASTCodeParser,
    IDependencyResolver,
    IFileSystem,
)

@dataclass
class PositionCoordinateDTO:
    line: int
    col: int

    def to_dict(self) -> dict:
        return {"line": self.line, "col": self.col}

@dataclass
class CodePositionDTO:
    start: PositionCoordinateDTO
    end: PositionCoordinateDTO

    def to_dict(self) -> dict:
        return {
            "start": self.start.to_dict(),
            "end": self.end.to_dict(),
        }

@dataclass
class ModuleSummaryDTO:
    path: str
    module: str
    position: list[CodePositionDTO]
    description: str
    dependencies: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "module": self.module,
            "position": [p.to_dict() for p in self.position],
            "description": self.description,
            "dependencies": self.dependencies,
        }

@dataclass
class SummarizeFilesRequest:
    nl: str
    target_files: list[dict]
    min_probability: float = 0.90
    prompt_for_ai_gateway: str = "Read the files based on the context, output a summary of what they do"
    root_path: str = "."

@dataclass
class SummarizeFilesResponse:
    summaries: list[ModuleSummaryDTO] = field(default_factory=list)
    total_files_processed: int = 0
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "summaries": [s.to_dict() for s in self.summaries],
            "total_files_processed": self.total_files_processed,
            "latency_ms": self.latency_ms,
        }


class SummarizeFilesUseCase:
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

    def _process_file(
        self,
        target_path: str,
        nl: str,
        prompt: str,
        root_path: str,
    ) -> ModuleSummaryDTO | None:
        abs_root = os.path.abspath(root_path)
        clean_rel = target_path.lstrip("/\\")
        full_path = os.path.join(abs_root, clean_rel)

        try:
            content = self._fs.read_text(full_path)
        except Exception:
            return None

        # Extract AST spans
        extracted_spans = self._ast.extract_spans(clean_rel, content)
        positions = [
            CodePositionDTO(
                start=PositionCoordinateDTO(line=s.start.line, col=s.start.col),
                end=PositionCoordinateDTO(line=s.end.line, col=s.end.col),
            )
            for _, s in extracted_spans
        ]
        if not positions:
            # Fallback to whole file span
            line_count = len(content.splitlines()) or 1
            positions = [
                CodePositionDTO(
                    start=PositionCoordinateDTO(line=1, col=0),
                    end=PositionCoordinateDTO(line=line_count, col=0),
                )
            ]

        # Extract outline for imports
        outline = self._ast.parse_outline(clean_rel, content)
        resolved_deps = [
            self._resolver.resolve(imp, clean_rel) for imp in outline.imports
        ]

        # Summarize module
        module_name, description = self._gateway.summarize(
            nl=nl,
            path=clean_rel,
            content=content,
            prompt=prompt,
        )

        formatted_path = f"/{clean_rel}" if not clean_rel.startswith("/") else clean_rel
        return ModuleSummaryDTO(
            path=formatted_path,
            module=module_name,
            position=positions,
            description=description,
            dependencies=resolved_deps,
        )

    def execute(self, request: SummarizeFilesRequest) -> SummarizeFilesResponse:
        t_start = time.perf_counter()

        # Filter target files by min_probability
        eligible_paths: list[str] = []
        for tf in request.target_files:
            prob = tf.get("probability", 1.0)
            if prob >= request.min_probability:
                eligible_paths.append(tf.get("path", ""))

        eligible_paths = [p for p in eligible_paths if p]
        if not eligible_paths:
            return SummarizeFilesResponse(
                summaries=[],
                total_files_processed=0,
                latency_ms=round((time.perf_counter() - t_start) * 1000, 2),
            )

        summaries: list[ModuleSummaryDTO] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(eligible_paths))) as executor:
            futures = {
                executor.submit(
                    self._process_file,
                    p,
                    request.nl,
                    request.prompt_for_ai_gateway,
                    request.root_path,
                ): p
                for p in eligible_paths
            }
            for fut in concurrent.futures.as_completed(futures):
                res = fut.result()
                if res:
                    summaries.append(res)

        # Sort by path for determinism
        summaries.sort(key=lambda s: s.path)

        latency = round((time.perf_counter() - t_start) * 1000, 2)
        return SummarizeFilesResponse(
            summaries=summaries,
            total_files_processed=len(eligible_paths),
            latency_ms=latency,
        )
