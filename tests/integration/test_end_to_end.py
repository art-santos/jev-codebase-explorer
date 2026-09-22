# tests/integration/test_end_to_end.py
import json
import shutil
import tempfile
from pathlib import Path
from src.adapters.disk_file_system import DiskFileSystem
from src.adapters.ast_code_parser import AstCodeParser
from src.adapters.ast_md_storage import AstMarkdownStorage
from src.adapters.laya_reranker import LayaSemanticReranker
from src.adapters.ripgrep_search import RipgrepSearchEngine
from src.adapters.ai_gateway import FastLocalAIGateway
from src.adapters.doc_dependency_resolver import DocDependencyResolver
from src.adapters.http_controller import JevServiceContainer, HttpJevController
from src.adapters.schemas import (
    IndexCodebaseRequestDTO,
    FindRequestDTO,
    ExpandRequestDTO,
    OutputASTRequestDTO,
    ListTargetFilesRequestDTO,
    SummarizeRequestDTO,
    BulkEditRequestDTO,
)

def test_full_jev_pipeline_end_to_end():
    temp_dir = tempfile.mkdtemp()
    try:
        root = Path(temp_dir)

        # 1. Create sample codebase hierarchy:
        # /API/ROUTES/stripe.ts
        # /API/SCHEMAS/payment.ts
        # /FRONTEND/App.tsx
        # /SERVICES/worker.py
        api_routes = root / "API" / "ROUTES"
        api_routes.mkdir(parents=True, exist_ok=True)
        (api_routes / "stripe.ts").write_text(
            'import { Effect } from "effect";\n'
            'import { PaymentSchema } from "../SCHEMAS/payment";\n'
            'export class paymentModal {\n'
            '    handleStripeWebhook() {\n'
            '        return "webhook_ok";\n'
            '    }\n'
            '}\n'
            'function test_webhook_event() {}\n',
            encoding="utf-8"
        )

        api_schemas = root / "API" / "SCHEMAS"
        api_schemas.mkdir(parents=True, exist_ok=True)
        (api_schemas / "payment.ts").write_text(
            'export interface PaymentProviderSchemas {\n'
            '    id: string;\n'
            '    amount: number;\n'
            '}\n',
            encoding="utf-8"
        )

        frontend = root / "FRONTEND"
        frontend.mkdir(parents=True, exist_ok=True)
        (frontend / "App.tsx").write_text(
            'export function App() {\n'
            '    return <div>Checkout Page</div>;\n'
            '}\n',
            encoding="utf-8"
        )

        services = root / "SERVICES"
        services.mkdir(parents=True, exist_ok=True)
        (services / "worker.py").write_text(
            'import pydantic\n'
            'class PaymentWorker:\n'
            '    def run(self): pass\n'
            'def test_worker_run(): pass\n',
            encoding="utf-8"
        )

        # 2. Wire service container with real adapters
        container = JevServiceContainer(
            search_engine=RipgrepSearchEngine(),
            reranker=LayaSemanticReranker(),
            ast_parser=AstCodeParser(),
            storage=AstMarkdownStorage(root_dir=temp_dir),
            ai_gateway=FastLocalAIGateway(),
            dependency_resolver=DocDependencyResolver(root_dir=temp_dir),
            file_system=DiskFileSystem(),
            root_path=temp_dir,
        )
        controller = HttpJevController(container)

        # 3. Test indexCodebase
        index_res = controller.index_codebase(IndexCodebaseRequestDTO(root_path=temp_dir))
        assert index_res["total_files"] == 4
        assert len(index_res["added"]) == 4

        # Verify markdown storage
        md_file = root / ".jev" / "ast_index" / "API" / "ROUTES" / "stripe.ts.md"
        assert md_file.exists()
        assert "paymentModal" in md_file.read_text(encoding="utf-8")

        # 4. Test find("possible locations of webhook")
        find_res = controller.find(FindRequestDTO(query="possible locations of webhook", top_k=3, root_path=temp_dir))
        assert len(find_res) > 0
        assert any(n["id"] == "api" for n in find_res)

        # 5. Test expand("api")
        expand_res = controller.expand(ExpandRequestDTO(target_ids="api", root_path=temp_dir))
        assert len(expand_res) == 1
        children_ids = [c["id"] for c in expand_res[0]["children"]]
        assert "api-routes" in children_ids
        assert "api-schemas" in children_ids

        # 6. Test outputAST("API/ROUTES/stripe.ts")
        ast_out = controller.output_ast(OutputASTRequestDTO(path="API/ROUTES/stripe.ts", root_path=temp_dir))
        assert "paymentModal" in ast_out
        assert "test_webhook_event" in ast_out

        # 7. Test listTargetFiles (Classify RAG)
        classify_res = controller.list_target_files(
            ListTargetFilesRequestDTO(
                NL="What are the Payment Provider Related files?",
                CLASSIFY_BASED_ON=["Payment", "Checkout", "Stripe"],
                threshold=0.50,
                root_path=temp_dir,
            )
        )
        paths = classify_res.get("PATHS", [])
        assert len(paths) >= 1
        # Check stripe.ts was retrieved
        stripe_match = next((p for p in paths if "stripe.ts" in p["path"]), None)
        assert stripe_match is not None
        assert len(stripe_match["internal_modules"]) > 0

        # 8. Test summarize
        summ_res = controller.summarize(
            SummarizeRequestDTO(
                NL="For files with over 90% probability, execute a parallel summary",
                min_probability=0.50,
                target_files=[{"path": "/API/ROUTES/stripe.ts", "probability": 0.95}],
                root_path=temp_dir,
            )
        )
        assert summ_res["total_files_processed"] == 1
        summary = summ_res["summaries"][0]
        assert "stripe.ts" in summary["path"]
        assert summary["module"] == "paymentModal"
        assert len(summary["position"]) >= 1
        assert any("https://effect.website/docs" in dep for dep in summary["dependencies"])

        # 9. Test bulkEdit
        edit_res = controller.bulk_edit(
            BulkEditRequestDTO(
                root_path=temp_dir,
                files_to_edit=[
                    {
                        "path": "/API/ROUTES/stripe.ts",
                        "POSITION": {"start": {"line": 3, "col": 13}, "end": {"line": 3, "col": 25}},
                        "replace_with": "paymentModalUpdated",
                    }
                ]
            )
        )
        assert edit_res["success"] is True
        assert "/API/ROUTES/stripe.ts" in edit_res["modified_files"]

        # Verify edited file content
        content_after_edit = (api_routes / "stripe.ts").read_text(encoding="utf-8")
        assert "paymentModalUpdated" in content_after_edit

    finally:
        shutil.rmtree(temp_dir)
