# src/use_cases/list_target_files.py
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from src.domain.ports import (
    ICodeSearchEngine,
    ISemanticReranker,
    IASTCodeParser,
    IASTMarkdownStorage,
    IFileSystem,
)

@dataclass
class TargetFileModuleDTO:
    module: str
    SCHEMAS: list[str] = field(default_factory=list)
    TEST_CASES: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "module": self.module,
            "SCHEMAS": self.SCHEMAS,
            "TEST_CASES": self.TEST_CASES,
        }

@dataclass
class TargetFilePathDTO:
    path: str
    probability: float
    internal_modules: list[TargetFileModuleDTO] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "probability": round(self.probability, 4),
            "internal_modules": [m.to_dict() for m in self.internal_modules],
        }

@dataclass
class ListTargetFilesRequest:
    nl: str
    classify_based_on: list[str]
    threshold: float = 0.60
    root_path: str = "."

@dataclass
class ListTargetFilesResponse:
    PATHS: list[TargetFilePathDTO] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "PATHS": [p.to_dict() for p in self.PATHS],
            "latency_ms": self.latency_ms,
        }

class ListTargetFilesUseCase:
    def __init__(
        self,
        search_engine: ICodeSearchEngine,
        reranker: ISemanticReranker,
        ast_parser: IASTCodeParser,
        storage: IASTMarkdownStorage,
        file_system: IFileSystem,
    ):
        self._search = search_engine
        self._reranker = reranker
        self._ast = ast_parser
        self._storage = storage
        self._fs = file_system

    def execute(self, request: ListTargetFilesRequest) -> ListTargetFilesResponse:
        t_start = time.perf_counter()
        abs_root = os.path.abspath(request.root_path)

        manifest = self._storage.load_index_manifest()
        raw_candidates = self._search.search_candidates(
            query=request.nl,
            categories=request.classify_based_on,
            root_path=request.root_path,
        )

        candidate_map: dict[str, list[str]] = {}
        for c in raw_candidates:
            rel = os.path.relpath(c.file_path, abs_root) if os.path.isabs(c.file_path) else c.file_path
            candidate_map.setdefault(rel, []).append(c.snippet)

        # Also search manifest if available for category keyword matches
        search_keywords = [k.lower() for k in request.classify_based_on + request.nl.split()]
        for rel_p, idx in manifest.items():
            if rel_p in candidate_map:
                continue
            lower_str = f"{rel_p} {' '.join(idx.outline.classes)} {' '.join(idx.outline.functions)} {' '.join(idx.outline.schemas)}".lower()
            if any(k in lower_str for k in search_keywords if len(k) > 2):
                candidate_map[rel_p] = [f"File: {rel_p}"]

        if not candidate_map:
            latency = round((time.perf_counter() - t_start) * 1000, 2)
            return ListTargetFilesResponse(PATHS=[], latency_ms=latency)

        file_list = list(candidate_map.keys())
        joined_texts = []
        for f in file_list:
            if f in manifest:
                idx = manifest[f]
                text = (
                    f"Path: {f}\n"
                    f"Classes: {', '.join(idx.outline.classes)}\n"
                    f"Schemas: {', '.join(idx.outline.schemas)}\n"
                    f"Functions: {', '.join(idx.outline.functions)}\n"
                    f"Docs: {idx.outline.docstring}"
                )
            else:
                text = f"Path: {f}\nSnippets:\n" + "\n".join(candidate_map[f])
            joined_texts.append(text)

        scoring_query = f"{request.nl} {' '.join(request.classify_based_on)}"
        scores = self._reranker.score_candidates(scoring_query, joined_texts)

        results: list[TargetFilePathDTO] = []
        for rel_p, score in zip(file_list, scores):
            if score < request.threshold:
                continue

            # Extract outline
            if rel_p in manifest:
                outline = manifest[rel_p].outline
            else:
                full_path = os.path.join(abs_root, rel_p)
                try:
                    content = self._fs.read_text(full_path)
                    outline = self._ast.parse_outline(rel_p, content)
                except Exception:
                    continue

            # Build internal modules
            modules: list[TargetFileModuleDTO] = []
            if outline.classes:
                for c in outline.classes:
                    modules.append(
                        TargetFileModuleDTO(
                            module=c,
                            SCHEMAS=outline.schemas,
                            TEST_CASES=outline.test_cases,
                        )
                    )
            else:
                mod_name = outline.functions[0] if outline.functions else Path(rel_p).stem
                modules.append(
                    TargetFileModuleDTO(
                        module=mod_name,
                        SCHEMAS=outline.schemas,
                        TEST_CASES=outline.test_cases,
                    )
                )

            # Format path with leading slash to match user spec convention
            formatted_path = f"/{rel_p}" if not rel_p.startswith("/") else rel_p
            results.append(
                TargetFilePathDTO(
                    path=formatted_path,
                    probability=score,
                    internal_modules=modules,
                )
            )

        results.sort(key=lambda p: p.probability, reverse=True)
        latency = round((time.perf_counter() - t_start) * 1000, 2)
        return ListTargetFilesResponse(PATHS=results, latency_ms=latency)
