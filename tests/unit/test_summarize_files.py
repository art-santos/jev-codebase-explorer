# tests/unit/test_summarize_files.py
from src.adapters.ast_code_parser import AstCodeParser
from src.adapters.doc_dependency_resolver import DocDependencyResolver
from src.adapters.ai_gateway import FastLocalAIGateway
from src.use_cases.summarize_files import (
    SummarizeFilesUseCase,
    SummarizeFilesRequest,
)

class MockFileSystem:
    def __init__(self, files):
        self.files = files

    def read_text(self, path: str):
        clean = path.lstrip("/")
        for k, v in self.files.items():
            if k.lstrip("/") == clean or clean.endswith(k.lstrip("/")):
                return v
        raise FileNotFoundError(path)

def test_summarize_files_parallel_and_dependency_rule():
    code_payments = (
        'import { Effect } from "effect";\n'
        'import { helper } from "./utils/helper";\n'
        'export class paymentModal {\n'
        '    render() {}\n'
        '}\n'
    )
    fs = MockFileSystem({
        "payments.ts": code_payments,
        "low_prob.ts": "export const low = 1;",
    })
    parser = AstCodeParser()
    resolver = DocDependencyResolver(root_dir=".")
    gateway = FastLocalAIGateway()

    use_case = SummarizeFilesUseCase(
        ai_gateway=gateway,
        ast_parser=parser,
        dependency_resolver=resolver,
        file_system=fs,
    )

    req = SummarizeFilesRequest(
        nl="For files with over 90% probability, execute a parallel summary",
        min_probability=0.90,
        target_files=[
            {"path": "payments.ts", "probability": 0.95},
            {"path": "low_prob.ts", "probability": 0.40},
        ],
    )

    res = use_case.execute(req)
    assert res.total_files_processed == 1
    assert len(res.summaries) == 1
    summary = res.summaries[0]
    assert "payments.ts" in summary.path
    assert summary.module == "paymentModal"
    assert len(summary.position) >= 1
    # Check dependency resolution: external library converted to doc page, local to path
    assert any("https://effect.website/docs" in dep for dep in summary.dependencies)
    assert any("helper" in dep for dep in summary.dependencies)
