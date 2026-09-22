# src/use_cases/explore_hierarchy.py
import os
import re
from dataclasses import dataclass, field
from src.domain.ports import IASTMarkdownStorage, ISemanticReranker, ICodeSearchEngine
from src.domain.value_objects import PathNode

def sanitize_id(path: str) -> str:
    """Generate a clean slug identifier from path."""
    clean = path.strip("/\\").replace("\\", "/")
    slug = re.sub(r"[^A-Za-z0-9_-]", "-", clean).lower()
    return slug or "root"


@dataclass
class HierarchyNode:
    id: str
    name: str
    path: str
    is_directory: bool
    depth: int
    probability: float = 0.0
    summary: str = ""
    children: dict[str, "HierarchyNode"] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "path": self.path,
            "probability": round(self.probability, 4),
            "is_directory": self.is_directory,
            "children_count": len(self.children),
        }


class ExplorationHierarchyManager:
    """Builds and caches a 3-layer exploration tree from the codebase and AST index."""

    def __init__(
        self,
        storage: IASTMarkdownStorage,
        reranker: ISemanticReranker,
        search_engine: ICodeSearchEngine | None = None,
        root_path: str = ".",
    ):
        self._storage = storage
        self._reranker = reranker
        self._search = search_engine
        self.root_path = os.path.abspath(root_path)

        self._tree: HierarchyNode = HierarchyNode(
            id="root",
            name="root",
            path="/",
            is_directory=True,
            depth=0,
        )
        self._id_index: dict[str, HierarchyNode] = {"root": self._tree}
        self._last_query: str = ""

        self._build_tree()

    def _build_tree(self) -> None:
        manifest = self._storage.load_index_manifest()
        self._tree = HierarchyNode(id="root", name="root", path="/", is_directory=True, depth=0)
        self._id_index = {"root": self._tree}

        for rel_path in sorted(manifest.keys()):
            parts = rel_path.split("/")
            curr = self._tree
            accum_path = ""

            for i, part in enumerate(parts):
                is_file = (i == len(parts) - 1)
                accum_path = f"{accum_path}/{part}" if accum_path else f"/{part}"
                node_id = sanitize_id(accum_path)

                if node_id not in curr.children:
                    node = HierarchyNode(
                        id=node_id,
                        name=part,
                        path=accum_path,
                        is_directory=not is_file,
                        depth=i + 1,
                    )
                    curr.children[node_id] = node
                    self._id_index[node_id] = node
                curr = curr.children[node_id]

    def _collect_node_text(self, node: HierarchyNode) -> str:
        """Collect text and AST descriptors under a node to compute semantic relevance."""
        texts = [node.name]
        try:
            md = self._storage.read_ast_markdown(node.path.lstrip("/"))
            texts.append(md)
        except Exception:
            pass

        for child in list(node.children.values())[:10]:
            texts.append(child.name)
            try:
                cmd = self._storage.read_ast_markdown(child.path.lstrip("/"))
                texts.append(cmd[:300])
            except Exception:
                pass

        return "\n".join(texts)

    def find(self, query: str, top_k: int = 5) -> list[dict]:
        """Layer 1: Find top candidate entry points in the codebase."""
        self._last_query = query
        layer1_nodes = list(self._tree.children.values())

        if not layer1_nodes:
            return []

        node_texts = [self._collect_node_text(node) for node in layer1_nodes]
        scores = self._reranker.score_candidates(query, node_texts)

        for node, score in zip(layer1_nodes, scores):
            node.probability = score

        layer1_nodes.sort(key=lambda n: n.probability, reverse=True)
        return [n.to_dict() for n in layer1_nodes[:top_k]]

    def expand(self, target_ids: str | list[str | dict], query: str | None = None) -> list[dict]:
        """Layers 2 & 3: Expand specified node IDs to reveal and score children."""
        active_query = query or self._last_query or "general relevance"

        # Normalize target IDs
        ids_to_expand: list[str] = []
        if isinstance(target_ids, str):
            ids_to_expand = [target_ids]
        elif isinstance(target_ids, list):
            for item in target_ids:
                if isinstance(item, str):
                    ids_to_expand.append(item)
                elif isinstance(item, dict) and "id" in item:
                    ids_to_expand.append(item["id"])

        results: list[dict] = []
        for tid in ids_to_expand:
            clean_id = sanitize_id(tid)
            node = self._id_index.get(clean_id)
            if not node:
                continue

            children = list(node.children.values())
            if children:
                child_texts = [self._collect_node_text(c) for c in children]
                scores = self._reranker.score_candidates(active_query, child_texts)
                for c, score in zip(children, scores):
                    c.probability = score
                children.sort(key=lambda c: c.probability, reverse=True)

            results.append({
                "id": node.id,
                "path": node.path,
                "children": [c.to_dict() for c in children],
            })

        return results

    def output_ast(self, path: str) -> str:
        """Output the AST overview markdown for a given path."""
        clean_path = path.lstrip("/\\")

        # Check if it's an exact file
        try:
            return self._storage.read_ast_markdown(clean_path)
        except Exception:
            pass

        # If it's a directory, build an aggregated directory summary
        target_id = sanitize_id(f"/{clean_path}" if not clean_path.startswith("/") else clean_path)
        node = self._id_index.get(target_id)
        if node and node.is_directory:
            md_lines = [
                f"# Directory AST Overview: `{node.path}`",
                f"- **Sub-nodes Count:** {len(node.children)}",
                "",
                "## Immediate Children",
            ]
            for c in node.children.values():
                kind = "📁 Dir" if c.is_directory else "📄 File"
                md_lines.append(f"- {kind} `{c.path}` (id: `{c.id}`)")

            return "\n".join(md_lines)

        return f"# AST Not Found for `{path}`\nPlease run `indexCodebase` first."
