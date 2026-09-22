# tests/unit/test_ast_navigator.py
import tempfile
import pytest
from pathlib import Path
from src.adapters.ast_grep_navigator import AstGrepNavigator
from src.adapters.exploration_memory import ExplorationMemoryStore
from src.domain.entities import PinnedMemoryItem
from src.use_cases.navigate_ast import NavigateAstUseCase

def test_ast_grep_navigator_file_outline_ts():
    nav = AstGrepNavigator()
    sample_file = Path("/home/dev-env/zipfy-monorepo-transposed/contracts/schemas/checkout.schema.ts")
    if not sample_file.exists():
        pytest.skip("Monorepo sample file not available")

    outline = nav.get_file_outline(str(sample_file))
    assert len(outline.schemas) >= 3
    schema_names = [s.name for s in outline.schemas]
    assert "InitiateCheckoutRequest" in schema_names
    assert "InitiateCheckoutResponse" in schema_names
    assert len(outline.dependencies) >= 1
    dep_sources = [d.source for d in outline.dependencies]
    assert "effect" in dep_sources or "./common.schema.js" in dep_sources

def test_ast_grep_navigator_inspect_schema():
    nav = AstGrepNavigator()
    sample_file = Path("/home/dev-env/zipfy-monorepo-transposed/contracts/schemas/checkout.schema.ts")
    if not sample_file.exists():
        pytest.skip("Monorepo sample file not available")

    inspected = nav.inspect_schema(str(sample_file), "InitiateCheckoutRequest")
    assert inspected["schema"] == "InitiateCheckoutRequest"
    assert "fields" in inspected
    assert len(inspected["fields"]) >= 4
    field_names = [f["name"] for f in inspected["fields"]]
    assert "userId" in field_names
    assert "amount" in field_names

def test_ast_grep_navigator_typespec_outline():
    nav = AstGrepNavigator()
    sample_file = Path("/home/dev-env/zipfy-monorepo-transposed/contracts/typespec/models/checkout.tsp")
    if not sample_file.exists():
        pytest.skip("TypeSpec file not available")

    outline = nav.get_file_outline(str(sample_file))
    assert len(outline.schemas) >= 1
    schema_names = [s.name for s in outline.schemas]
    assert "InitiateCheckoutRequest" in schema_names

def test_exploration_memory_lifecycle():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = ExplorationMemoryStore(tmpdir)
        session = "agent-run-1"

        # 1. Push first item
        item1 = PinnedMemoryItem(
            id="",
            path="contracts/schemas/checkout.schema.ts",
            reason="Checkout schemas",
            schemas=["InitiateCheckoutRequest"],
        )
        saved1 = store.push(session, item1)
        assert saved1.path == "contracts/schemas/checkout.schema.ts"

        # 2. Push second item
        item2 = PinnedMemoryItem(
            id="",
            path="contracts/schemas/common.schema.ts",
            reason="Value objects",
            schemas=["Money", "UserId"],
        )
        store.push(session, item2)

        # 3. List
        items = store.list_items(session)
        assert len(items) == 2
        paths = [it.path for it in items]
        assert "contracts/schemas/checkout.schema.ts" in paths
        assert "contracts/schemas/common.schema.ts" in paths

        # 4. Push same file again with extra schema -> merges schemas
        item1_updated = PinnedMemoryItem(
            id="",
            path="contracts/schemas/checkout.schema.ts",
            reason="Updated reason",
            schemas=["PaymentStatusResponse"],
        )
        store.push(session, item1_updated)
        items_after_merge = store.list_items(session)
        assert len(items_after_merge) == 2
        checkout_item = next(it for it in items_after_merge if it.path == "contracts/schemas/checkout.schema.ts")
        assert "InitiateCheckoutRequest" in checkout_item.schemas
        assert "PaymentStatusResponse" in checkout_item.schemas
        assert checkout_item.reason == "Updated reason"

        # 5. Remove one
        removed = store.remove(session, "contracts/schemas/common.schema.ts")
        assert removed is True
        assert len(store.list_items(session)) == 1

        # 6. Clear
        store.clear(session)
        assert len(store.list_items(session)) == 0

def test_navigate_ast_use_case_flow():
    with tempfile.TemporaryDirectory() as tmpdir:
        nav = AstGrepNavigator()
        store = ExplorationMemoryStore(tmpdir)
        uc = NavigateAstUseCase(nav, store, default_root="/home/dev-env/zipfy-monorepo-transposed")

        # 1. Tree overview
        tree = uc.tree_overview(depth=1)
        assert "root_name" in tree
        assert len(tree.get("children", [])) > 0

        # 2. File outline
        sample_path = "/home/dev-env/zipfy-monorepo-transposed/contracts/schemas/checkout.schema.ts"
        if Path(sample_path).exists():
            outline = uc.outline(sample_path)
            assert outline["type"] == "file"
            assert len(outline["schemas"]) >= 3

            # 3. Inspect schema
            inspected = uc.inspect_schema(sample_path, "InitiateCheckoutRequest")
            assert inspected["schema"] == "InitiateCheckoutRequest"

            # 4. Push to memory
            pushed = uc.push_to_memory(
                path=sample_path,
                reason="Needed for checkout flow",
                schemas=["InitiateCheckoutRequest"],
                session_id="session-test",
            )
            assert pushed["status"] == "pinned"

            # 5. Get memory
            mem = uc.get_memory("session-test")
            assert mem["count"] == 1
            assert mem["items"][0]["path"] == sample_path

def test_pure_ast_extractor_python():
    from src.adapters.pure_ast_extractor import PureAstExtractor
    from src.adapters.ast_filters import filter_python_ast, AstViewFilter

    extractor = PureAstExtractor()
    sample_code = """
import os
from dataclasses import dataclass

@dataclass
class UserCredentials:
    username: str
    token: str

def login(creds: UserCredentials) -> bool:
    if not creds.token:
        return False
    return True
"""
    # 1. Pure AST Extraction
    pure_ast = extractor.extract_python(sample_code, file_path="sample.py")
    assert pure_ast["language"] == "python"
    assert pure_ast["ast"]["_type"] == "Module"
    assert len(pure_ast["ast"]["body"]) == 4

    # 2. Filter schemas & dependencies
    filtered = filter_python_ast(pure_ast)
    assert len(filtered.dependencies) == 2
    assert len(filtered.schemas) == 1
    assert filtered.schemas[0].name == "UserCredentials"
    assert len(filtered.schemas[0].fields) == 2

    # 3. Zoom Level 2: Outline view
    outline_view = AstViewFilter.zoom_level_2_outline(filtered)
    assert outline_view["schemas_count"] == 1
    assert outline_view["dependencies_count"] == 2

    # 4. Zoom Level 3: Inspect schema
    inspect_view = AstViewFilter.zoom_level_3_inspect(filtered, "UserCredentials")
    assert inspect_view["schema"] == "UserCredentials"
    assert len(inspect_view["fields"]) == 2
    assert inspect_view["fields"][0]["name"] == "username"
    assert inspect_view["fields"][0]["type"] == "str"

def test_live_tree_symlink_and_category_resolution():
    nav = AstGrepNavigator()
    sample_root = "/home/dev-env/zipfy-monorepo-transposed"
    if not Path(sample_root).exists():
        pytest.skip("Monorepo not available")

    overview = nav.get_tree_overview(sample_root, depth=1)
    assert "categories" in overview
    assert "core_code" in overview["categories"]
    assert "specs_and_rules" in overview["categories"]
    assert "agent_workspace" in overview["categories"]
    assert "manifests_and_configs" in overview["categories"]

    # Verify symlinked directories (.agents, .opencode) are recognized as directories
    names = [c["name"] for c in overview["children"]]
    assert ".agents" in names
    assert ".opencode" in names
    agents_node = next(c for c in overview["children"] if c["name"] == ".agents")
    assert agents_node["type"] == "directory"
    assert agents_node.get("is_symlink") is True

    # Verify specs & rules (rules, workflows, projects) are included
    assert "rules" in names
    assert "workflows" in names
    assert "projects" in names
