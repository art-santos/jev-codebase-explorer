# tests/unit/test_index_codebase.py
import tempfile
import shutil
from pathlib import Path
from src.adapters.disk_file_system import DiskFileSystem
from src.adapters.ast_code_parser import AstCodeParser
from src.adapters.ast_md_storage import AstMarkdownStorage
from src.use_cases.index_codebase import IndexCodebaseUseCase, IndexCodebaseRequest

def test_index_and_reindex_codebase():
    temp_dir = tempfile.mkdtemp()
    try:
        # Create a mini codebase
        src_dir = Path(temp_dir) / "src" / "payments"
        src_dir.mkdir(parents=True, exist_ok=True)
        py_file = src_dir / "stripe.py"
        py_file.write_text(
            "class StripeProvider:\n"
            "    def create_intent(self, amount: int):\n"
            "        pass\n"
            "\n"
            "def test_stripe_intent():\n"
            "    pass\n",
            encoding="utf-8"
        )

        fs = DiskFileSystem()
        parser = AstCodeParser()
        storage = AstMarkdownStorage(root_dir=temp_dir)
        use_case = IndexCodebaseUseCase(fs, parser, storage)

        # 1. First index
        res1 = use_case.execute(IndexCodebaseRequest(root_path=temp_dir))
        assert len(res1.added) == 1
        assert "src/payments/stripe.py" in res1.added[0]
        assert res1.unchanged == 0

        # Verify markdown file exists and contains outline
        md_file = Path(temp_dir) / ".jev" / "ast_index" / "src" / "payments" / "stripe.py.md"
        assert md_file.exists()
        md_text = md_file.read_text(encoding="utf-8")
        assert "StripeProvider" in md_text
        assert "test_stripe_intent" in md_text

        # 2. Reindex with no changes
        res2 = use_case.execute(IndexCodebaseRequest(root_path=temp_dir))
        assert len(res2.added) == 0
        assert len(res2.updated) == 0
        assert res2.unchanged == 1

        # 3. Modify the file
        py_file.write_text(
            "class StripeProvider:\n"
            "    def create_intent(self, amount: int):\n"
            "        return True\n"
            "\n"
            "class RefundService:\n"
            "    pass\n",
            encoding="utf-8"
        )

        res3 = use_case.execute(IndexCodebaseRequest(root_path=temp_dir))
        assert len(res3.updated) == 1
        assert res3.unchanged == 0

        # Verify markdown updated
        updated_md = md_file.read_text(encoding="utf-8")
        assert "RefundService" in updated_md

    finally:
        shutil.rmtree(temp_dir)
