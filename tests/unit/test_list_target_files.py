# tests/unit/test_list_target_files.py
from src.domain.ports import RawCandidate
from src.domain.entities import ASTFileIndex, ASTNodeOutline
from src.use_cases.list_target_files import (
    ListTargetFilesUseCase,
    ListTargetFilesRequest,
)
from tests.unit.test_explore_hierarchy import MockStorage, MockReranker

class DummySearchEngine:
    def __init__(self, candidates):
        self.candidates = candidates

    def search_candidates(self, query: str, categories: list[str], root_path: str):
        return self.candidates

class DummyParser:
    def parse_outline(self, file_path: str, content: str):
        return ASTNodeOutline(file_path=file_path)

    def extract_modules(self, file_path: str, content: str):
        return []

    def extract_spans(self, file_path: str, content: str):
        return []

class DummyFileSystem:
    def read_text(self, file_path: str):
        return ""

def test_list_target_files_structured_output():
    manifest = {
        "src/payments/stripe_provider.ts": ASTFileIndex(
            relative_path="src/payments/stripe_provider.ts",
            md_relative_path="src/payments/stripe_provider.ts.md",
            content_hash="h1",
            mtime=1.0,
            outline=ASTNodeOutline(
                file_path="src/payments/stripe_provider.ts",
                classes=["paymentProvider"],
                schemas=["PaymentProviderSchemas"],
                test_cases=["test_payment_intent_succeeds"],
            ),
        )
    }
    storage = MockStorage(manifest, {})
    search_engine = DummySearchEngine([
        RawCandidate("src/payments/stripe_provider.ts", 1, "class paymentProvider")
    ])
    reranker = MockReranker()
    parser = DummyParser()
    fs = DummyFileSystem()

    use_case = ListTargetFilesUseCase(
        search_engine=search_engine,
        reranker=reranker,
        ast_parser=parser,
        storage=storage,
        file_system=fs,
    )

    req = ListTargetFilesRequest(
        nl="What are the Payment Provider Related files?",
        classify_based_on=["Payment", "Checkout", "Stripe"],
        threshold=0.50,
    )
    res = use_case.execute(req)

    assert len(res.PATHS) == 1
    target = res.PATHS[0]
    assert target.path == "/src/payments/stripe_provider.ts"
    assert target.probability >= 0.50
    assert len(target.internal_modules) == 1
    assert target.internal_modules[0].module == "paymentProvider"
    assert target.internal_modules[0].SCHEMAS == ["PaymentProviderSchemas"]
    assert target.internal_modules[0].TEST_CASES == ["test_payment_intent_succeeds"]
