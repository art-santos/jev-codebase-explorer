# tests/unit/test_explore_hierarchy.py
from src.domain.entities import ASTFileIndex, ASTNodeOutline
from src.domain.ports import IASTMarkdownStorage, ISemanticReranker
from src.use_cases.explore_hierarchy import ExplorationHierarchyManager

class MockStorage(IASTMarkdownStorage):
    def __init__(self, manifest, files):
        self._manifest = manifest
        self._files = files

    def save_ast_markdown(self, relative_path: str, markdown_content: str) -> str:
        return relative_path

    def read_ast_markdown(self, path: str) -> str:
        clean = path.lstrip("/")
        if clean in self._files:
            return self._files[clean]
        raise FileNotFoundError(f"Not found: {clean}")

    def load_index_manifest(self) -> dict[str, ASTFileIndex]:
        return self._manifest

    def save_index_manifest(self, manifest: dict[str, ASTFileIndex]) -> None:
        self._manifest = manifest


class MockReranker(ISemanticReranker):
    def score_candidates(self, query: str, texts: list[str]) -> list[float]:
        scores = []
        for t in texts:
            t_lower = t.lower()
            if "webhook" in t_lower or "api" in t_lower or "route" in t_lower:
                scores.append(0.95)
            elif "services" in t_lower:
                scores.append(0.80)
            elif "frontend" in t_lower:
                scores.append(0.10)
            else:
                scores.append(0.50)
        return scores


def test_find_expand_and_output_ast():
    manifest = {
        "API/ROUTES/stripe.ts": ASTFileIndex(
            relative_path="API/ROUTES/stripe.ts",
            md_relative_path="API/ROUTES/stripe.ts.md",
            content_hash="h1",
            mtime=1.0,
            outline=ASTNodeOutline("API/ROUTES/stripe.ts", functions=["handleStripeWebhook"]),
        ),
        "API/SCHEMAS/payment.ts": ASTFileIndex(
            relative_path="API/SCHEMAS/payment.ts",
            md_relative_path="API/SCHEMAS/payment.ts.md",
            content_hash="h2",
            mtime=1.0,
            outline=ASTNodeOutline("API/SCHEMAS/payment.ts", schemas=["PaymentSchema"]),
        ),
        "FRONTEND/App.tsx": ASTFileIndex(
            relative_path="FRONTEND/App.tsx",
            md_relative_path="FRONTEND/App.tsx.md",
            content_hash="h3",
            mtime=1.0,
            outline=ASTNodeOutline("FRONTEND/App.tsx"),
        ),
        "SERVICES/worker.ts": ASTFileIndex(
            relative_path="SERVICES/worker.ts",
            md_relative_path="SERVICES/worker.ts.md",
            content_hash="h4",
            mtime=1.0,
            outline=ASTNodeOutline("SERVICES/worker.ts"),
        ),
    }

    files = {
        "API/ROUTES/stripe.ts": "# AST Outline: API/ROUTES/stripe.ts\n## Functions\n- handleStripeWebhook\n",
        "API/SCHEMAS/payment.ts": "# AST Outline: API/SCHEMAS/payment.ts\n## Schemas\n- PaymentSchema\n",
    }

    storage = MockStorage(manifest, files)
    reranker = MockReranker()
    manager = ExplorationHierarchyManager(storage, reranker)

    # 1. find query
    top_nodes = manager.find("possible locations of webhook")
    assert len(top_nodes) >= 3
    # Check top nodes have id and probability
    assert any(n["id"] == "api" and n["probability"] >= 0.90 for n in top_nodes)

    # 2. expand single id: "api"
    expanded_api = manager.expand("api")
    assert len(expanded_api) == 1
    children = expanded_api[0]["children"]
    assert any(c["id"] == "api-routes" for c in children)
    assert any(c["id"] == "api-schemas" for c in children)

    # 3. expand multiple: [{"id": "api-routes"}, {"id": "api-schemas"}]
    expanded_sub = manager.expand([{"id": "api-routes"}, {"id": "api-schemas"}])
    assert len(expanded_sub) == 2

    # 4. outputAST for file
    ast_md = manager.output_ast("API/ROUTES/stripe.ts")
    assert "handleStripeWebhook" in ast_md

    # 5. outputAST for directory
    dir_md = manager.output_ast("API")
    assert "Directory AST Overview" in dir_md
