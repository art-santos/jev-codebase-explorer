# src/adapters/ast_filters.py
import re
from typing import Any
from src.domain.entities import SchemaItem, DependencyItem, FileAstOutline

IMPORT_SYMS_REGEX = re.compile(
    r"""(?:import\s*(?:type\s*)?(?:\{([^}]+)\}|([A-Za-z0-9_]+)|\*\s*as\s*([A-Za-z0-9_]+))\s*from\s*["']([^"']+)["']|require\s*\(\s*["']([^"']+)["']\))""",
    re.MULTILINE,
)

def _extract_py_type_annotation(node_dict: dict[str, Any] | None) -> str:
    """Reconstructs type annotation string from Python AST dict."""
    if not node_dict:
        return "Any"
    ntype = node_dict.get("_type")
    if ntype == "Name":
        return node_dict.get("id", "Any")
    elif ntype == "Constant":
        return repr(node_dict.get("value"))
    elif ntype == "Subscript":
        val = _extract_py_type_annotation(node_dict.get("value"))
        sl = _extract_py_type_annotation(node_dict.get("slice"))
        return f"{val}[{sl}]"
    elif ntype == "Tuple":
        elts = [_extract_py_type_annotation(e) for e in node_dict.get("elts", [])]
        return ", ".join(elts)
    elif ntype == "Attribute":
        val = _extract_py_type_annotation(node_dict.get("value"))
        return f"{val}.{node_dict.get('attr', '')}"
    elif ntype == "BinOp":
        left = _extract_py_type_annotation(node_dict.get("left"))
        right = _extract_py_type_annotation(node_dict.get("right"))
        return f"{left} | {right}"
    return "Any"


def filter_python_ast(pure_ast_data: dict[str, Any]) -> FileAstOutline:
    """Filters a pure Python AST dictionary into clean schemas and dependencies."""
    file_path = pure_ast_data.get("file_path", "")
    ast_root = pure_ast_data.get("ast")
    if not ast_root or not isinstance(ast_root, dict):
        return FileAstOutline(path=file_path)

    body = ast_root.get("body", [])
    dependencies: list[DependencyItem] = []
    schemas: list[SchemaItem] = []
    exports: list[str] = []

    for item in body:
        itype = item.get("_type")
        line = item.get("_lineno", 0)

        if itype == "Import":
            for alias in item.get("names", []):
                src = alias.get("name", "")
                dependencies.append(DependencyItem(source=src, line=line))
                exports.append(alias.get("asname") or src)

        elif itype == "ImportFrom":
            mod = item.get("module") or ""
            level = item.get("level", 0)
            prefix = "." * level
            full_mod = f"{prefix}{mod}" if prefix else mod
            syms = [a.get("name") for a in item.get("names", []) if a.get("name")]
            dependencies.append(
                DependencyItem(
                    source=full_mod,
                    imported_symbols=syms,
                    is_relative=level > 0,
                    line=line,
                )
            )

        elif itype == "ClassDef":
            c_name = item.get("name", "")
            bases = [_extract_py_type_annotation(b) for b in item.get("bases", [])]
            fields: list[str] = []

            for member in item.get("body", []):
                if member.get("_type") == "AnnAssign":
                    target = member.get("target", {})
                    if target.get("_type") == "Name":
                        f_name = target.get("id", "")
                        f_type = _extract_py_type_annotation(member.get("annotation"))
                        fields.append(f"{f_name}: {f_type}")

            is_schema = any(b.lower() in ("basemodel", "typeddict", "schema") for b in bases)
            kind = "schema" if is_schema else "class"
            sig = f"class {c_name}({', '.join(bases)})" if bases else f"class {c_name}"

            schemas.append(
                SchemaItem(
                    name=c_name,
                    kind=kind,
                    signature=sig,
                    line=line,
                    is_exported=not c_name.startswith("_"),
                    fields=fields,
                )
            )
            exports.append(c_name)

    return FileAstOutline(
        path=file_path,
        schemas=schemas,
        dependencies=dependencies,
        exports=exports,
    )


def filter_polyglot_ast(pure_ast_data: dict[str, Any]) -> FileAstOutline:
    """Filters pure ast-grep outline items into clean schemas and dependencies."""
    file_path = pure_ast_data.get("file_path", "")
    items = pure_ast_data.get("items", [])

    dependencies: list[DependencyItem] = []
    schemas: list[SchemaItem] = []
    exports: list[str] = []
    seen_schemas = set()

    for it in items:
        is_imp = it.get("isImport", False)
        sym_type = it.get("symbolType", "")
        name = it.get("name", "")
        sig = it.get("signature", "")
        line = it.get("range", {}).get("start", {}).get("line", 0) + 1
        is_exported = it.get("isExported", False)

        if is_imp:
            clean_src = name.strip("\"'")
            match = IMPORT_SYMS_REGEX.search(sig)
            syms: list[str] = []
            if match:
                if match.group(1):
                    syms = [s.strip() for s in match.group(1).split(",") if s.strip()]
                elif match.group(2):
                    syms = [match.group(2).strip()]
                elif match.group(3):
                    syms = [f"* as {match.group(3).strip()}"]

            dependencies.append(
                DependencyItem(
                    source=clean_src,
                    imported_symbols=syms,
                    is_relative=clean_src.startswith("."),
                    line=line,
                )
            )
        else:
            if is_exported:
                exports.append(name)

            is_schema_like = (
                sym_type in ("struct", "interface", "type", "class", "model")
                or "Schema.Struct" in sig
                or "Schema" in name
                or "Payload" in name
                or "Request" in name
                or "Response" in name
                or (sym_type == "constant" and name and name[0].isupper())
            )

            if is_schema_like and name not in seen_schemas:
                seen_schemas.add(name)
                kind = sym_type if sym_type in ("struct", "interface", "type", "class") else "schema"
                schemas.append(
                    SchemaItem(
                        name=name,
                        kind=kind,
                        signature=sig.strip(),
                        line=line,
                        is_exported=is_exported,
                    )
                )

    return FileAstOutline(
        path=file_path,
        schemas=schemas,
        dependencies=dependencies,
        exports=exports,
    )


class AstViewFilter:
    """Progressive Disclosure Zoom Functions for Codebase Exploration."""

    @staticmethod
    def zoom_level_1_topology(tree_overview: dict[str, Any]) -> dict[str, Any]:
        """Layer 1: High-level topology overview with semantic categories.

        Groups items into Core Code, Specs & Rules, Agent State, and Configs.
        """
        children = tree_overview.get("children", [])
        categorized: dict[str, list[dict[str, Any]]] = {
            "core_code": [],
            "specs_and_rules": [],
            "agent_workspace": [],
            "manifests_and_configs": [],
        }

        for child in children:
            name = child.get("name", "")
            if name in ("apps", "contracts", "packages", "supabase", "drizzle", "scripts"):
                categorized["core_code"].append(child)
            elif name in ("rules", "workflows", "projects"):
                categorized["specs_and_rules"].append(child)
            elif name in (".agents", ".opencode", ".caveman", ".scratch", ".turbo"):
                categorized["agent_workspace"].append(child)
            else:
                categorized["manifests_and_configs"].append(child)

        return {
            "root_name": tree_overview.get("root_name") or tree_overview.get("name") or "root",
            "path": tree_overview.get("path", "/"),
            "depth": tree_overview.get("depth", 1),
            "total_root_items": tree_overview.get("item_count", len(children)),
            "categories": categorized,
            "children": children,
        }

    @staticmethod
    def zoom_level_2_outline(outline: FileAstOutline) -> dict[str, Any]:
        """Layer 2: Schema & Dependency Outline (Zero implementation bodies)."""
        return {
            "type": "file",
            "path": outline.path,
            "schemas_count": len(outline.schemas),
            "schemas": [
                {
                    "name": s.name,
                    "kind": s.kind,
                    "signature": s.signature,
                    "line": s.line,
                    "is_exported": s.is_exported,
                    "fields_preview": s.fields[:5] if s.fields else [],
                }
                for s in outline.schemas
            ],
            "dependencies_count": len(outline.dependencies),
            "dependencies": [
                {
                    "source": d.source,
                    "imported_symbols": d.imported_symbols,
                    "is_relative": d.is_relative,
                    "line": d.line,
                }
                for d in outline.dependencies
            ],
            "exports": outline.exports,
        }

    @staticmethod
    def zoom_level_3_inspect(outline: FileAstOutline, target_schema: str) -> dict[str, Any]:
        """Layer 3: Target schema deep-dive (field names, types, and constraints)."""
        for s in outline.schemas:
            if s.name == target_schema:
                parsed_fields = []
                for f in s.fields:
                    if ":" in f:
                        parts = f.split(":", 1)
                        name_part = parts[0].strip()
                        type_part = parts[1].strip()
                        opt = "?" in name_part or "optional" in type_part.lower()
                        parsed_fields.append({
                            "name": name_part.rstrip("?"),
                            "type": type_part,
                            "optional": opt,
                        })
                    else:
                        parsed_fields.append({"name": f, "type": "Any", "optional": False})

                return {
                    "file": outline.path,
                    "schema": s.name,
                    "kind": s.kind,
                    "signature": s.signature,
                    "line": s.line,
                    "fields_count": len(parsed_fields),
                    "fields": parsed_fields,
                }

        return {"error": f"Schema '{target_schema}' not found in {outline.path}"}
