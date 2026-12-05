# src/adapters/http_controller.py
import json
import os
from http.server import HTTPServer, BaseHTTPRequestHandler
import logfire
from src.domain.ports import (
    ICodeSearchEngine,
    ISemanticReranker,
    IASTCodeParser,
    IASTMarkdownStorage,
    IAIGateway,
    IDependencyResolver,
    IFileSystem,
    IAstNavigator,
    IExplorationMemoryStore,
)
from src.adapters.ast_grep_navigator import AstGrepNavigator
from src.adapters.exploration_memory import ExplorationMemoryStore
from src.use_cases.index_codebase import IndexCodebaseUseCase, IndexCodebaseRequest
from src.use_cases.explore_hierarchy import ExplorationHierarchyManager
from src.use_cases.list_target_files import ListTargetFilesUseCase, ListTargetFilesRequest
from src.use_cases.summarize_files import SummarizeFilesUseCase, SummarizeFilesRequest
from src.use_cases.bulk_edit import BulkEditUseCase, BulkEditRequest
from src.use_cases.navigate_ast import NavigateAstUseCase
from src.adapters.schemas import (
    IndexCodebaseRequestDTO,
    IndexCodebaseResponseDTO,
    AstDiffRequestDTO,
    FindRequestDTO,
    ExpandRequestDTO,
    OutputASTRequestDTO,
    ListTargetFilesRequestDTO,
    SummarizeRequestDTO,
    BulkEditRequestDTO,
    NavTreeRequestDTO,
    NavOutlineRequestDTO,
    NavInspectRequestDTO,
    NavDepsRequestDTO,
    NavPushMemoryRequestDTO,
    NavGetMemoryRequestDTO,
    NavClearMemoryRequestDTO,
)

logfire.configure(send_to_logfire=False)

class JevServiceContainer:
    def __init__(
        self,
        search_engine: ICodeSearchEngine,
        reranker: ISemanticReranker,
        ast_parser: IASTCodeParser,
        storage: IASTMarkdownStorage,
        ai_gateway: IAIGateway,
        dependency_resolver: IDependencyResolver,
        file_system: IFileSystem,
        root_path: str = ".",
        navigator: IAstNavigator | None = None,
        memory_store: IExplorationMemoryStore | None = None,
    ):
        self.root_path = os.path.abspath(root_path)
        self.fs = file_system
        self.ast_parser = ast_parser
        self.storage = storage
        self.reranker = reranker
        self.search_engine = search_engine
        self.ai_gateway = ai_gateway
        self.resolver = dependency_resolver
        self.navigator = navigator or AstGrepNavigator()
        self.memory_store = memory_store or ExplorationMemoryStore(root_dir=self.root_path)

        self.index_uc = IndexCodebaseUseCase(file_system, ast_parser, storage)
        self.explore_manager = ExplorationHierarchyManager(storage, reranker, search_engine, self.root_path)
        self.list_targets_uc = ListTargetFilesUseCase(search_engine, reranker, ast_parser, storage, file_system)
        self.summarize_uc = SummarizeFilesUseCase(ai_gateway, ast_parser, dependency_resolver, file_system)
        self.bulk_edit_uc = BulkEditUseCase(file_system, ast_parser, storage)
        self.nav_uc = NavigateAstUseCase(self.navigator, self.memory_store, self.root_path)

    def refresh_hierarchy(self) -> None:
        self.explore_manager = ExplorationHierarchyManager(
            self.storage,
            self.reranker,
            self.search_engine,
            self.root_path,
        )


class HttpJevController:
    def __init__(self, container: JevServiceContainer):
        self.c = container

    def index_codebase(self, dto: IndexCodebaseRequestDTO) -> dict:
        with logfire.span("jev.index_codebase"):
            res = self.c.index_uc.execute(
                IndexCodebaseRequest(
                    root_path=dto.root_path or self.c.root_path,
                    force=dto.force,
                    ignore_patterns=dto.ignore_patterns,
                )
            )
            self.c.refresh_hierarchy()
            return {
                "added": res.added,
                "updated": res.updated,
                "deleted": res.deleted,
                "unchanged": res.unchanged,
                "total_files": res.total_files,
                "ast_index_path": res.ast_index_path,
                "tree_json_path": res.tree_json_path,
                "index_json_path": res.index_json_path,
                "ast_json_path": res.ast_json_path,
                "codebase_ast_path": res.codebase_ast_path,
                "ast_diff_path": res.ast_diff_path,
                "previous_registry_path": res.previous_registry_path,
                "diff_summary": res.diff_summary,
                "duration_ms": res.duration_ms,
            }

    def get_ast_diff(self, dto: AstDiffRequestDTO) -> dict:
        target_root = dto.root_path or self.c.root_path
        diff_file = Path(target_root) / ".jev" / "ast_diff.json"
        if not diff_file.exists():
            # Check zipfy bundled location
            zipfy_diff = Path("/home/dev-env/opencode-jev-tools/src/data/zipfy/ast_diff.json")
            if zipfy_diff.exists():
                diff_file = zipfy_diff
            else:
                return {"error": "No AST diff available. Run indexCodebase first."}
        try:
            return json.loads(diff_file.read_text(encoding="utf-8"))
        except Exception as e:
            return {"error": f"Failed to read AST diff: {e}"}

    def find(self, dto: FindRequestDTO) -> list[dict]:
        with logfire.span("jev.find", query=dto.query):
            return self.c.explore_manager.find(dto.query, top_k=dto.top_k)

    def expand(self, dto: ExpandRequestDTO) -> list[dict]:
        with logfire.span("jev.expand", target_ids=str(dto.target_ids)):
            return self.c.explore_manager.expand(dto.target_ids, query=dto.query)

    def output_ast(self, dto: OutputASTRequestDTO) -> str:
        with logfire.span("jev.output_ast", path=dto.path):
            return self.c.explore_manager.output_ast(dto.path)

    def list_target_files(self, dto: ListTargetFilesRequestDTO) -> dict:
        with logfire.span("jev.list_target_files", nl=dto.NL):
            res = self.c.list_targets_uc.execute(
                ListTargetFilesRequest(
                    nl=dto.NL,
                    classify_based_on=dto.CLASSIFY_BASED_ON,
                    threshold=dto.threshold,
                    root_path=dto.root_path or self.c.root_path,
                )
            )
            return res.to_dict()

    def summarize(self, dto: SummarizeRequestDTO) -> dict:
        with logfire.span("jev.summarize", nl=dto.NL):
            res = self.c.summarize_uc.execute(
                SummarizeFilesRequest(
                    nl=dto.NL,
                    target_files=dto.target_files,
                    min_probability=dto.min_probability,
                    prompt_for_ai_gateway=dto.prompt_for_ai_gateway,
                    root_path=dto.root_path or self.c.root_path,
                )
            )
            return res.to_dict()

    def bulk_edit(self, dto: BulkEditRequestDTO) -> dict:
        with logfire.span("jev.bulk_edit", count=len(dto.files_to_edit)):
            res = self.c.bulk_edit_uc.execute(
                BulkEditRequest(
                    files_to_edit=dto.files_to_edit,
                    dry_run=dto.dry_run,
                    root_path=dto.root_path or self.c.root_path,
                )
            )
            return res.to_dict()

    def nav_tree(self, dto: NavTreeRequestDTO) -> dict:
        with logfire.span("jev.nav_tree", depth=dto.depth):
            return self.c.nav_uc.tree_overview(root_path=dto.root_path or self.c.root_path, depth=dto.depth)

    def nav_outline(self, dto: NavOutlineRequestDTO) -> dict:
        with logfire.span("jev.nav_outline", path=dto.path):
            return self.c.nav_uc.outline(target_path=dto.path, root_path=dto.root_path or self.c.root_path)

    def nav_inspect(self, dto: NavInspectRequestDTO) -> dict:
        with logfire.span("jev.nav_inspect", path=dto.path, schema=dto.schema_name):
            return self.c.nav_uc.inspect_schema(file_path=dto.path, schema_name=dto.schema_name, root_path=dto.root_path or self.c.root_path)

    def nav_deps(self, dto: NavDepsRequestDTO) -> dict:
        with logfire.span("jev.nav_deps", target=dto.target):
            return self.c.nav_uc.find_dependencies(symbol_or_path=dto.target, root_path=dto.root_path or self.c.root_path)

    def nav_push_memory(self, dto: NavPushMemoryRequestDTO) -> dict:
        with logfire.span("jev.nav_push_memory", path=dto.path):
            return self.c.nav_uc.push_to_memory(
                path=dto.path,
                reason=dto.reason,
                schemas=dto.schemas,
                session_id=dto.session_id,
                metadata=dto.metadata,
            )

    def nav_get_memory(self, dto: NavGetMemoryRequestDTO) -> dict:
        with logfire.span("jev.nav_get_memory", session_id=dto.session_id):
            return self.c.nav_uc.get_memory(session_id=dto.session_id)

    def nav_clear_memory(self, dto: NavClearMemoryRequestDTO) -> dict:
        with logfire.span("jev.nav_clear_memory", session_id=dto.session_id):
            return self.c.nav_uc.clear_memory(session_id=dto.session_id)
