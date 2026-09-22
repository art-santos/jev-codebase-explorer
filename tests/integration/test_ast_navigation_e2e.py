# tests/integration/test_ast_navigation_e2e.py
import tempfile
from pathlib import Path
from src.adapters.disk_file_system import DiskFileSystem
from src.adapters.ast_code_parser import AstCodeParser
from src.adapters.ast_md_storage import AstMarkdownStorage
from src.adapters.laya_reranker import LayaSemanticReranker
from src.adapters.ripgrep_search import RipgrepSearchEngine
from src.adapters.ai_gateway import FastLocalAIGateway
from src.adapters.doc_dependency_resolver import DocDependencyResolver
from src.adapters.ast_grep_navigator import AstGrepNavigator
from src.adapters.exploration_memory import ExplorationMemoryStore
from src.adapters.http_controller import JevServiceContainer, HttpJevController
from src.adapters.schemas import (
    NavTreeRequestDTO,
    NavOutlineRequestDTO,
    NavInspectRequestDTO,
    NavDepsRequestDTO,
    NavPushMemoryRequestDTO,
    NavGetMemoryRequestDTO,
    NavClearMemoryRequestDTO,
)

def test_ast_navigation_controller_e2e():
    temp_dir = tempfile.mkdtemp()
    monorepo = "/home/dev-env/zipfy-monorepo-transposed"

    container = JevServiceContainer(
        search_engine=RipgrepSearchEngine(),
        reranker=LayaSemanticReranker(),
        ast_parser=AstCodeParser(),
        storage=AstMarkdownStorage(root_dir=temp_dir),
        ai_gateway=FastLocalAIGateway(),
        dependency_resolver=DocDependencyResolver(root_dir=temp_dir),
        file_system=DiskFileSystem(),
        root_path=monorepo,
        navigator=AstGrepNavigator(),
        memory_store=ExplorationMemoryStore(root_dir=temp_dir),
    )
    controller = HttpJevController(container)

    # 1. Tree overview endpoint
    tree_res = controller.nav_tree(NavTreeRequestDTO(depth=1))
    assert tree_res["root_name"] == "zipfy-monorepo-transposed"
    assert len(tree_res["children"]) > 0

    # 2. Outline endpoint
    sample_file = f"{monorepo}/contracts/schemas/checkout.schema.ts"
    if Path(sample_file).exists():
        outline_res = controller.nav_outline(NavOutlineRequestDTO(path=sample_file))
        assert outline_res["type"] == "file"
        assert len(outline_res["schemas"]) >= 3

        # 3. Inspect schema endpoint
        inspect_res = controller.nav_inspect(NavInspectRequestDTO(path=sample_file, schema_name="InitiateCheckoutRequest"))
        assert inspect_res["schema"] == "InitiateCheckoutRequest"
        assert len(inspect_res["fields"]) > 0

        # 4. Deps endpoint
        deps_res = controller.nav_deps(NavDepsRequestDTO(target=sample_file))
        assert deps_res["is_path"] is True
        assert len(deps_res["outbound_dependencies"]) > 0

        # 5. Push to memory endpoint
        session = "integration-agent"
        push_res = controller.nav_push_memory(
            NavPushMemoryRequestDTO(
                path="contracts/schemas/checkout.schema.ts",
                reason="Core checkout schemas",
                schemas=["InitiateCheckoutRequest"],
                session_id=session,
            )
        )
        assert push_res["status"] == "pinned"

        # 6. List memory endpoint
        list_res = controller.nav_get_memory(NavGetMemoryRequestDTO(session_id=session))
        assert list_res["count"] == 1
        assert list_res["items"][0]["path"] == "contracts/schemas/checkout.schema.ts"

        # 7. Clear memory endpoint
        clear_res = controller.nav_clear_memory(NavClearMemoryRequestDTO(session_id=session))
        assert clear_res["status"] == "cleared"
        assert controller.nav_get_memory(NavGetMemoryRequestDTO(session_id=session))["count"] == 0
