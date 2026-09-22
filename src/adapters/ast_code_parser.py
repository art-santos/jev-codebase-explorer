# src/adapters/ast_code_parser.py
import ast
import re
from src.domain.ports import IASTCodeParser
from src.domain.entities import ModuleMetadata, ASTNodeOutline
from src.domain.value_objects import CodeCoordinate, CodeSpan

TS_CLASS_REGEX = re.compile(r"^(?:export\s+)?(?:default\s+)?class\s+([A-Za-z0-9_]+)(?:\s+extends\s+([A-Za-z0-9_]+))?", re.MULTILINE)
TS_INTERFACE_REGEX = re.compile(r"^(?:export\s+)?(?:interface|type)\s+([A-Za-z0-9_]+)", re.MULTILINE)
TS_FUNC_REGEX = re.compile(r"^(?:export\s+)?(?:async\s+)?function\s+([A-Za-z0-9_]+)", re.MULTILINE)
TS_CONST_FUNC_REGEX = re.compile(r"^(?:export\s+)?const\s+([A-Za-z0-9_]+)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>", re.MULTILINE)
TS_TEST_REGEX = re.compile(r"""(?:describe|it|test)\s*\(\s*["']([^"']+)["']""", re.MULTILINE)
IMPORT_REGEX = re.compile(r"""(?:import\s+.*?from\s+["']([^"']+)["']|require\s*\(\s*["']([^"']+)["']\))""", re.MULTILINE)

class AstCodeParser(IASTCodeParser):
    """Hybrid AST parser: Python AST for Python files, regex AST for JS/TS/other languages."""

    def parse_outline(self, file_path: str, content: str) -> ASTNodeOutline:
        lines = content.splitlines()
        total_lines = len(lines)

        if file_path.endswith(".py"):
            return self._parse_python_outline(file_path, content, total_lines)
        else:
            return self._parse_regex_outline(file_path, content, total_lines)

    def _parse_python_outline(self, file_path: str, content: str, total_lines: int) -> ASTNodeOutline:
        try:
            tree = ast.parse(content, filename=file_path)
        except Exception:
            return self._parse_regex_outline(file_path, content, total_lines)

        docstring = ast.get_docstring(tree) or ""
        classes: list[str] = []
        functions: list[str] = []
        schemas: list[str] = []
        test_cases: list[str] = []
        imports: list[str] = []

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for alias in node.names:
                    imports.append(f"{mod}.{alias.name}" if mod else alias.name)
            elif isinstance(node, ast.ClassDef):
                base_names = [ast.unparse(b) for b in node.bases]
                is_schema = any("base" in b.lower() or "model" in b.lower() or "schema" in b.lower() for b in base_names)
                if is_schema or "schema" in node.name.lower():
                    schemas.append(node.name)
                else:
                    classes.append(node.name)
                # Check for test methods
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name.startswith("test_"):
                        test_cases.append(f"{node.name}.{sub.name}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("test_"):
                    test_cases.append(node.name)
                else:
                    functions.append(node.name)

        return ASTNodeOutline(
            file_path=file_path,
            classes=classes,
            functions=functions,
            schemas=schemas,
            test_cases=test_cases,
            imports=imports,
            total_lines=total_lines,
            docstring=docstring,
        )

    def _parse_regex_outline(self, file_path: str, content: str, total_lines: int) -> ASTNodeOutline:
        classes = [m[0] for m in TS_CLASS_REGEX.findall(content)]
        schemas = TS_INTERFACE_REGEX.findall(content)
        functions = TS_FUNC_REGEX.findall(content) + TS_CONST_FUNC_REGEX.findall(content)
        tests = TS_TEST_REGEX.findall(content)

        raw_imports = IMPORT_REGEX.findall(content)
        imports = [imp[0] or imp[1] for imp in raw_imports if imp[0] or imp[1]]

        return ASTNodeOutline(
            file_path=file_path,
            classes=classes,
            functions=functions,
            schemas=schemas,
            test_cases=tests,
            imports=imports,
            total_lines=total_lines,
            docstring="",
        )

    def extract_modules(self, file_path: str, content: str) -> list[ModuleMetadata]:
        outline = self.parse_outline(file_path, content)
        primary_module = outline.classes[0] if outline.classes else (outline.functions[0] if outline.functions else "main")
        return [
            ModuleMetadata(
                module=primary_module,
                schemas=outline.schemas,
                test_cases=outline.test_cases,
            )
        ]

    def extract_spans(self, file_path: str, content: str) -> list[tuple[str, CodeSpan]]:
        lines = content.splitlines()
        spans: list[tuple[str, CodeSpan]] = []

        if file_path.endswith(".py"):
            try:
                tree = ast.parse(content, filename=file_path)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        start_line = node.lineno
                        start_col = node.col_offset
                        end_line = getattr(node, "end_lineno", node.lineno)
                        end_col = getattr(node, "end_col_offset", len(lines[end_line - 1]) if end_line <= len(lines) else 0)
                        spans.append((
                            node.name,
                            CodeSpan(
                                CodeCoordinate(start_line, start_col),
                                CodeCoordinate(end_line, end_col),
                            )
                        ))
                return spans
            except Exception:
                pass

        # Fallback to line regex scanning
        for idx, line in enumerate(lines, 1):
            cl = TS_CLASS_REGEX.match(line)
            if cl:
                spans.append((cl.group(1), CodeSpan(CodeCoordinate(idx, 0), CodeCoordinate(idx, len(line)))))
            fn = TS_FUNC_REGEX.match(line) or TS_CONST_FUNC_REGEX.match(line)
            if fn:
                spans.append((fn.group(1), CodeSpan(CodeCoordinate(idx, 0), CodeCoordinate(idx, len(line)))))

        return spans
