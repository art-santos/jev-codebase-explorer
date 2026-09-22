# tests/unit/test_domain.py
import pytest
from src.domain import (
    CodeCoordinate,
    CodeSpan,
    ConfidenceScore,
    DependencyRef,
    PathNode,
    ModuleMetadata,
    ClassifiedFile,
    ModuleSummary,
    EditOperation,
    EditTransaction,
    ASTNodeOutline,
)

def test_code_coordinate_validation():
    c = CodeCoordinate(line=1, col=0)
    assert c.line == 1 and c.col == 0

    with pytest.raises(ValueError, match="Line number must be >= 1"):
        CodeCoordinate(line=0, col=0)

    with pytest.raises(ValueError, match="Column number must be >= 0"):
        CodeCoordinate(line=1, col=-1)

def test_code_span_validation():
    s = CodeSpan(CodeCoordinate(1, 0), CodeCoordinate(2, 5))
    assert s.start.line == 1 and s.end.line == 2

    with pytest.raises(ValueError, match="Span start cannot be after end"):
        CodeSpan(CodeCoordinate(2, 5), CodeCoordinate(1, 0))

def test_confidence_score():
    score = ConfidenceScore(0.95)
    assert score.value == 0.95

    with pytest.raises(ValueError):
        ConfidenceScore(1.1)

def test_edit_transaction_validation():
    op1 = EditOperation("/a.py", CodeSpan(CodeCoordinate(1, 0), CodeCoordinate(2, 0)), "new1")
    op2 = EditOperation("/a.py", CodeSpan(CodeCoordinate(3, 0), CodeCoordinate(4, 0)), "new2")
    tx = EditTransaction([op1, op2])
    tx.validate_invariants()

    op_overlap = EditOperation("/a.py", CodeSpan(CodeCoordinate(1, 5), CodeCoordinate(3, 5)), "bad")
    tx_bad = EditTransaction([op1, op_overlap])
    with pytest.raises(ValueError, match="Overlapping edit spans"):
        tx_bad.validate_invariants()

def test_ast_outline_defaults():
    outline = ASTNodeOutline(file_path="foo.py")
    assert outline.classes == []
    assert outline.functions == []
    assert outline.total_lines == 0
