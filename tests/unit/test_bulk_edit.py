# tests/unit/test_bulk_edit.py
import tempfile
import shutil
from pathlib import Path
from src.adapters.disk_file_system import DiskFileSystem
from src.use_cases.bulk_edit import BulkEditUseCase, BulkEditRequest

def test_bulk_edit_multi_span_reverse_order():
    temp_dir = tempfile.mkdtemp()
    try:
        p = Path(temp_dir) / "payments.ts"
        p.write_text(
            "const a = 'original_a';\n"
            "const b = 'original_b';\n"
            "const c = 'original_c';\n",
            encoding="utf-8"
        )

        fs = DiskFileSystem()
        use_case = BulkEditUseCase(file_system=fs)

        # Replace 'original_a' on line 1, and 'original_c' on line 3
        req = BulkEditRequest(
            root_path=temp_dir,
            files_to_edit=[
                {
                    "path": "/payments.ts",
                    "POSITION": {"start": {"line": 1, "col": 10}, "end": {"line": 1, "col": 22}},
                    "replace_with": "paymentModal",
                },
                {
                    "path": "/payments.ts",
                    "POSITION": {"start": {"line": 3, "col": 10}, "end": {"line": 3, "col": 22}},
                    "replace_with": "paymentCaptured",
                },
            ]
        )

        res = use_case.execute(req)
        assert res.success is True
        assert len(res.modified_files) == 1

        updated_text = p.read_text(encoding="utf-8")
        assert "paymentModal" in updated_text
        assert "paymentCaptured" in updated_text
        assert "original_b" in updated_text

    finally:
        shutil.rmtree(temp_dir)

def test_bulk_edit_aborts_on_overlap():
    temp_dir = tempfile.mkdtemp()
    try:
        p = Path(temp_dir) / "app.ts"
        p.write_text("abcdefghijklmnop\n", encoding="utf-8")

        fs = DiskFileSystem()
        use_case = BulkEditUseCase(file_system=fs)

        req = BulkEditRequest(
            root_path=temp_dir,
            files_to_edit=[
                {
                    "path": "/app.ts",
                    "POSITION": {"start": {"line": 1, "col": 0}, "end": {"line": 1, "col": 6}},
                    "replace_with": "1",
                },
                {
                    "path": "/app.ts",
                    "POSITION": {"start": {"line": 1, "col": 4}, "end": {"line": 1, "col": 10}},
                    "replace_with": "2",
                },
            ]
        )
        res = use_case.execute(req)
        assert res.success is False
        assert "Overlapping edit spans" in (res.error or "")
        # Content unchanged
        assert p.read_text(encoding="utf-8") == "abcdefghijklmnop\n"
    finally:
        shutil.rmtree(temp_dir)
