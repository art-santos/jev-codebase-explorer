# src/adapters/structure_exporter.py
import json
import os
from pathlib import Path
from src.domain.entities import ASTFileIndex

def export_structure_tree(root_path: str, files: list[str]) -> dict:
    """Build a nested hierarchical JSON tree of all files and folders."""
    abs_root = os.path.abspath(root_path)
    tree = {
        "name": os.path.basename(abs_root) or "root",
        "path": "/",
        "type": "directory",
        "children": {},
    }

    for rel_path in sorted(files):
        parts = rel_path.split("/")
        curr = tree
        accum_path = ""

        for i, part in enumerate(parts):
            accum_path = f"{accum_path}/{part}" if accum_path else f"/{part}"
            full_sub_path = os.path.join(abs_root, accum_path.lstrip("/\\"))
            is_dir_on_disk = os.path.isdir(full_sub_path)
            is_file = (i == len(parts) - 1) and not is_dir_on_disk

            if part not in curr["children"]:
                if is_file:
                    ext = os.path.splitext(part)[1].lower()
                    node_item = {
                        "name": part,
                        "path": accum_path,
                        "type": "file",
                        "ext": ext,
                    }
                    if os.path.islink(full_sub_path):
                        node_item["is_symlink"] = True
                    curr["children"][part] = node_item
                else:
                    node_dir = {
                        "name": part,
                        "path": accum_path,
                        "type": "directory",
                        "children": {},
                    }
                    if os.path.islink(full_sub_path):
                        node_dir["is_symlink"] = True
                    curr["children"][part] = node_dir
            curr = curr["children"][part]

    def _convert_children_to_list(node: dict) -> dict:
        if node["type"] == "directory":
            children_dict = node.pop("children", {})
            sorted_children = sorted(
                children_dict.values(),
                key=lambda x: (0 if x["type"] == "directory" else 1, x["name"])
            )
            node["children"] = [_convert_children_to_list(c) for c in sorted_children]
            node["item_count"] = len(node["children"])
        return node

    return _convert_children_to_list(tree)


def export_structure_index(root_path: str, files: list[str]) -> dict:
    """Build a flat indexed map with parent/children IDs for O(1) random lookup."""
    index: dict[str, dict] = {
        "root": {
            "id": "root",
            "name": os.path.basename(os.path.abspath(root_path)) or "root",
            "path": "/",
            "type": "directory",
            "parent_id": None,
            "children_ids": [],
            "depth": 0,
        }
    }

    for rel_path in sorted(files):
        parts = rel_path.split("/")
        curr_id = "root"
        accum_path = ""

        for i, part in enumerate(parts):
            is_file = (i == len(parts) - 1)
            accum_path = f"{accum_path}/{part}" if accum_path else f"/{part}"
            # Slugify ID
            node_id = accum_path.strip("/").replace("/", "--").replace(".", "-").lower()

            if node_id not in index:
                index[node_id] = {
                    "id": node_id,
                    "name": part,
                    "path": accum_path,
                    "type": "file" if is_file else "directory",
                    "parent_id": curr_id,
                    "children_ids": [],
                    "depth": i + 1,
                }
                if node_id not in index[curr_id]["children_ids"]:
                    index[curr_id]["children_ids"].append(node_id)

            curr_id = node_id

    return index


def export_ast_semantic_map(manifest: dict[str, ASTFileIndex]) -> dict:
    """Build a semantic JSON map indexing schemas, classes, exports, and imports."""
    data = {}
    for rel_path, idx in manifest.items():
        data[rel_path] = {
            "path": f"/{rel_path}" if not rel_path.startswith("/") else rel_path,
            "classes": idx.outline.classes,
            "schemas": idx.outline.schemas,
            "functions": idx.outline.functions,
            "test_cases": idx.outline.test_cases,
            "imports": idx.outline.imports,
            "total_lines": idx.outline.total_lines,
            "docstring": idx.outline.docstring,
        }
    return data

def export_codebase_ast_json(manifest: dict[str, ASTFileIndex], root_path: str = ".") -> dict:
    """Build a comprehensive codebase AST JSON mapping all indexed files to their structured schemas and dependencies."""
    return {
        "root": os.path.basename(os.path.abspath(root_path)) or "root",
        "total_files": len(manifest),
        "files": export_ast_semantic_map(manifest),
    }
