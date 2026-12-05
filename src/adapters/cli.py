# src/adapters/cli.py
import argparse
import json
import os
import sys
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.syntax import Syntax
from rich.tree import Tree

from src.adapters.server import create_default_container
from src.adapters.http_controller import HttpJevController
from src.adapters.schemas import (
    IndexCodebaseRequestDTO,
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

PACKAGE_ROOT = Path(__file__).parent.parent.parent.resolve()

console = Console()

def get_controller(root_dir: str = ".", use_zipfy: bool = False) -> HttpJevController:
    if use_zipfy:
        root_dir = str(PACKAGE_ROOT)
    container = create_default_container(root_dir)
    return HttpJevController(container)

def cmd_index(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    dto = IndexCodebaseRequestDTO(root_path=args.path, force=args.force)
    res = c.index_codebase(dto)

    if args.json:
        print(json.dumps(res, indent=2))
        return

    table = Table(title="⚡ Codebase AST Indexing Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Added", str(len(res["added"])))
    table.add_row("Updated", str(len(res["updated"])))
    table.add_row("Deleted", str(len(res["deleted"])))
    table.add_row("Unchanged", str(res["unchanged"]))
    table.add_row("Total Files", str(res["total_files"]))
    table.add_row("Index Path", res["ast_index_path"])
    if res.get("tree_json_path"):
        table.add_row("Structure Tree", res["tree_json_path"])
    if res.get("index_json_path"):
        table.add_row("Structure Index", res["index_json_path"])
    if res.get("ast_json_path"):
        table.add_row("AST Semantic Map", res["ast_json_path"])
    if res.get("codebase_ast_path"):
        table.add_row("Codebase AST", res["codebase_ast_path"])
    if res.get("ast_diff_path"):
        table.add_row("AST Diff File", res["ast_diff_path"])
    if res.get("previous_registry_path"):
        table.add_row("Archived Registry", res["previous_registry_path"])
    if res.get("diff_summary"):
        ds = res["diff_summary"]
        diff_str = f"+{ds.get('files_added_count', 0)} / -{ds.get('files_deleted_count', 0)} / ~{ds.get('files_modified_count', 0)} files (schemas: +{ds.get('total_schemas_added', 0)} / -{ds.get('total_schemas_removed', 0)})"
        table.add_row("AST Diff Summary", diff_str)
    table.add_row("Duration", f"{res['duration_ms']}ms")
    console.print(table)

def cmd_find(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    dto = FindRequestDTO(query=args.query, top_k=args.limit, root_path=c.c.root_path)
    res = c.find(dto)

    if args.json:
        print(json.dumps(res, indent=2))
        return

    table = Table(title=f"🔍 Find: '{args.query}'")
    table.add_column("ID", style="bold yellow")
    table.add_column("Path", style="cyan")
    table.add_column("Confidence", style="green")
    table.add_column("Type")

    for item in res:
        kind = "📁 Dir" if item.get("is_directory") else "📄 File"
        score_pct = f"{item.get('probability', 0.0) * 100:.1f}%"
        table.add_row(item["id"], item["path"], score_pct, kind)

    console.print(table)

def cmd_expand(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    dto = ExpandRequestDTO(target_ids=args.ids, query=args.query, root_path=c.c.root_path)
    res = c.expand(dto)

    if args.json:
        print(json.dumps(res, indent=2))
        return

    for group in res:
        console.print(Panel(f"[bold cyan]Expanded ID:[/] {group['id']} ({group['path']})"))
        table = Table()
        table.add_column("Child ID", style="yellow")
        table.add_column("Path", style="white")
        table.add_column("Confidence", style="green")
        table.add_column("Kind")

        for ch in group.get("children", []):
            kind = "📁 Dir" if ch.get("is_directory") else "📄 File"
            score_pct = f"{ch.get('probability', 0.0) * 100:.1f}%"
            table.add_row(ch["id"], ch["path"], score_pct, kind)

        console.print(table)

def cmd_ast(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    dto = OutputASTRequestDTO(path=args.target_path, root_path=c.c.root_path)
    res = c.output_ast(dto)

    if args.json:
        print(json.dumps({"path": args.target_path, "ast_markdown": res}, indent=2))
    else:
        console.print(Syntax(res, "markdown", theme="monokai", line_numbers=False))

def cmd_classify(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    categories = [cat.strip() for cat in args.classify.split(",") if cat.strip()]
    dto = ListTargetFilesRequestDTO(
        NL=args.nl,
        CLASSIFY_BASED_ON=categories,
        threshold=args.threshold,
        root_path=c.c.root_path,
    )
    res = c.list_target_files(dto)

    if args.json:
        print(json.dumps(res, indent=2))
        return

    table = Table(title=f"🎯 Target Files for: '{args.nl}'")
    table.add_column("Path", style="cyan")
    table.add_column("Prob", style="green")
    table.add_column("Modules / Schemas / Tests", style="white")

    for p in res.get("PATHS", []):
        prob_str = f"{p['probability']*100:.1f}%"
        mod_descs = []
        for m in p.get("internal_modules", []):
            mod_descs.append(f"[bold]{m['module']}[/] (schemas: {len(m['SCHEMAS'])}, tests: {len(m['TEST_CASES'])})")
        table.add_row(p["path"], prob_str, "\n".join(mod_descs) or "-")

    console.print(table)
    console.print(f"Latency: {res.get('latency_ms', 0)}ms")

def cmd_summarize(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    if args.payload:
        data = json.loads(args.payload)
    elif args.file:
        data = json.loads(open(args.file, encoding="utf-8").read())
    else:
        console.print("[red]Error:[/] Provide --payload or --file")
        sys.exit(1)

    dto = SummarizeRequestDTO(**data)
    res = c.summarize(dto)
    print(json.dumps(res, indent=2))

def cmd_edit(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    if args.payload:
        data = json.loads(args.payload)
    elif args.file:
        data = json.loads(open(args.file, encoding="utf-8").read())
    else:
        console.print("[red]Error:[/] Provide --payload or --file")
        sys.exit(1)

    dto = BulkEditRequestDTO(**data)
    res = c.bulk_edit(dto)
    print(json.dumps(res, indent=2))

def cmd_tree(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    dto = NavTreeRequestDTO(root_path=c.c.root_path, depth=args.depth)
    res = c.nav_tree(dto)
    if args.json:
        print(json.dumps(res, indent=2))
        return

    if "error" in res:
        console.print(f"[red]Error:[/] {res['error']}")
        return

    rtree = Tree(f"[bold cyan]{res.get('root_name', 'root')}/[/] (depth: {res.get('depth', 1)})")
    def _build_rich(node: dict, parent_tree: Tree):
        for ch in node.get("children", []):
            if ch.get("type") == "directory":
                sub = parent_tree.add(f"📁 [bold blue]{ch['name']}/[/] ({ch.get('item_count', 0)} items)")
                _build_rich(ch, sub)
            else:
                parent_tree.add(f"📄 {ch['name']}")
    _build_rich(res, rtree)
    console.print(rtree)

def cmd_outline(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    dto = NavOutlineRequestDTO(path=args.target_path, root_path=c.c.root_path)
    res = c.nav_outline(dto)
    if args.json:
        print(json.dumps(res, indent=2))
        return

    if res.get("type") == "directory":
        console.print(Panel(f"[bold cyan]Directory Outline:[/] {res['path']} ({res.get('files_count', 0)} files)"))
        for f in res.get("files", []):
            if not f.get("schemas") and not f.get("dependencies"):
                continue
            console.print(f"[bold yellow]📄 {f['path']}[/]")
            if f.get("schemas"):
                for s in f["schemas"]:
                    console.print(f"  🧬 [green]{s['kind']}[/] [bold]{s['name']}[/]: {s['signature']}")
            if f.get("dependencies"):
                for d in f["dependencies"]:
                    syms_str = f" ({', '.join(d['imported_symbols'])})" if d.get("imported_symbols") else ""
                    console.print(f"  📦 [cyan]from {d['source']}[/]{syms_str}")
    else:
        console.print(Panel(f"[bold cyan]File Outline:[/] {res['path']}"))
        if res.get("dependencies"):
            console.print("[bold]Dependencies (Imports):[/]")
            for d in res["dependencies"]:
                syms_str = f" ({', '.join(d['imported_symbols'])})" if d.get("imported_symbols") else ""
                console.print(f"  📦 [cyan]{d['source']}[/]{syms_str}")
        if res.get("schemas"):
            console.print("\n[bold]Schemas & Models:[/]")
            for s in res["schemas"]:
                console.print(f"  🧬 [green]{s['kind']}[/] [bold]{s['name']}[/] (line {s['line']})")
                console.print(f"     [dim]{s['signature']}[/]")

def cmd_inspect(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    dto = NavInspectRequestDTO(path=args.target_path, schema_name=args.schema_name, root_path=c.c.root_path)
    res = c.nav_inspect(dto)
    if args.json:
        print(json.dumps(res, indent=2))
        return
    if "error" in res:
        console.print(f"[red]Error:[/] {res['error']}")
        return
    console.print(Panel(f"[bold green]Schema:[/] {res.get('schema')} ({res.get('kind', 'struct')}) in [cyan]{res.get('file')}[/]"))
    if res.get("definition"):
        console.print(Syntax(res["definition"], "typescript", theme="monokai", line_numbers=True))
    elif res.get("fields"):
        table = Table(title=f"Fields of {res.get('schema')}")
        table.add_column("Field", style="cyan")
        table.add_column("Type", style="green")
        table.add_column("Optional", style="yellow")
        for f in res["fields"]:
            table.add_row(f.get("name"), f.get("type"), str(f.get("optional", False)))
        console.print(table)

def cmd_deps(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    dto = NavDepsRequestDTO(target=args.target, root_path=c.c.root_path)
    res = c.nav_deps(dto)
    if args.json:
        print(json.dumps(res, indent=2))
        return
    console.print(Panel(f"[bold cyan]Dependency Trace:[/] {res.get('target')}"))
    if res.get("outbound_dependencies"):
        console.print("[bold]Outbound (Imports):[/]")
        for o in res["outbound_dependencies"]:
            syms_str = f" ({', '.join(o.get('imported_symbols', []))})" if o.get("imported_symbols") else ""
            console.print(f"  ➡️ [cyan]{o.get('source')}[/]{syms_str}")
    console.print(f"\n[bold]Inbound Dependents ({res.get('inbound_dependents_count', 0)}):[/]")
    for ib in res.get("inbound_dependents", []):
        console.print(f"  ⬅️ [yellow]{ib.get('file')}[/]")

def cmd_memory(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    action = args.mem_action
    if action == "push":
        schemas = [s.strip() for s in args.schemas.split(",")] if getattr(args, "schemas", None) else []
        dto = NavPushMemoryRequestDTO(
            path=args.target_path,
            reason=args.reason or "",
            schemas=schemas,
            session_id=args.session,
        )
        res = c.nav_push_memory(dto)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            console.print(f"[green]✓ Pinned to memory:[/] {res['item']['path']}")
    elif action == "list":
        dto = NavGetMemoryRequestDTO(session_id=args.session)
        res = c.nav_get_memory(dto)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            table = Table(title=f"🧠 Exploration Memory (Session: {res.get('session_id')})")
            table.add_column("Path", style="cyan")
            table.add_column("Reason", style="white")
            table.add_column("Schemas", style="green")
            for it in res.get("items", []):
                table.add_row(it.get("path"), it.get("reason"), ", ".join(it.get("schemas", [])) or "-")
            console.print(table)
    elif action == "clear":
        dto = NavClearMemoryRequestDTO(session_id=args.session)
        res = c.nav_clear_memory(dto)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            console.print(f"[yellow]Cleared memory for session:[/] {res.get('session_id')}")

def cmd_pure_ast(args):
    from src.adapters.pure_ast_extractor import PureAstExtractor
    extractor = PureAstExtractor()
    res = extractor.extract_file(args.target_path)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        console.print(f"[green]✓ Pure AST saved to:[/] {args.output}")
    else:
        try:
            print(json.dumps(res, indent=2))
        except BrokenPipeError:
            pass

def cmd_diff(args):
    c = get_controller(args.path, use_zipfy=getattr(args, "zipfy", False))
    dto = AstDiffRequestDTO(root_path=c.c.root_path)
    res = c.get_ast_diff(dto)

    if args.json:
        try:
            print(json.dumps(res, indent=2))
        except BrokenPipeError:
            pass
        return

    if "error" in res:
        console.print(f"[red]Error:[/] {res['error']}")
        return

    summary = res.get("summary", {})
    console.print(Panel(f"[bold cyan]Codebase AST Diff[/] (version: [yellow]{res.get('current_version')}[/], prev: [yellow]{res.get('previous_version') or 'None'}[/])"))

    stable = Table(title="Diff Summary")
    stable.add_column("Category", style="cyan")
    stable.add_column("Count", style="green")
    stable.add_row("Files Added", f"+{summary.get('files_added_count', 0)}")
    stable.add_row("Files Deleted", f"-{summary.get('files_deleted_count', 0)}")
    stable.add_row("Files Modified", f"~{summary.get('files_modified_count', 0)}")
    stable.add_row("Files Unchanged", str(summary.get('files_unchanged_count', 0)))
    stable.add_row("Schemas Added", f"+{summary.get('total_schemas_added', 0)}")
    stable.add_row("Schemas Removed", f"-{summary.get('total_schemas_removed', 0)}")
    stable.add_row("Imports Added", f"+{summary.get('total_imports_added', 0)}")
    stable.add_row("Imports Removed", f"-{summary.get('total_imports_removed', 0)}")
    console.print(stable)

    if res.get("files_added"):
        console.print("\n[bold green]➕ Added Files:[/]")
        for fa in res["files_added"][:10]:
            sch_str = f" (schemas: {', '.join(fa.get('schemas_added', []))})" if fa.get("schemas_added") else ""
            console.print(f"  [green]+ {fa['file_path']}[/]{sch_str}")
        if len(res["files_added"]) > 10:
            console.print(f"  [dim]... and {len(res['files_added']) - 10} more files[/]")

    if res.get("files_deleted"):
        console.print("\n[bold red]➖ Deleted Files:[/]")
        for fd in res["files_deleted"][:10]:
            console.print(f"  [red]- {fd['file_path']}[/]")
        if len(res["files_deleted"]) > 10:
            console.print(f"  [dim]... and {len(res['files_deleted']) - 10} more files[/]")

    if res.get("files_modified"):
        console.print("\n[bold yellow]✏️ Modified Files (AST changes):[/]")
        for fm in res["files_modified"][:10]:
            changes = []
            if fm.get("schemas_added"):
                changes.append(f"[green]+schemas: {', '.join(fm['schemas_added'])}[/]")
            if fm.get("schemas_removed"):
                changes.append(f"[red]-schemas: {', '.join(fm['schemas_removed'])}[/]")
            if fm.get("imports_added"):
                changes.append(f"[cyan]+imports: {len(fm['imports_added'])}[/]")
            if fm.get("imports_removed"):
                changes.append(f"[magenta]-imports: {len(fm['imports_removed'])}[/]")
            change_details = f" ({'; '.join(changes)})" if changes else f" (lines: {fm.get('lines_delta', 0):+d})"
            console.print(f"  [yellow]~ {fm['file_path']}[/]{change_details}")
        if len(res["files_modified"]) > 10:
            console.print(f"  [dim]... and {len(res['files_modified']) - 10} more files[/]")

def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--path", "-p", default=".", help="Codebase root directory")
    common.add_argument("--zipfy", action="store_true", help="Query bundled Zipfy AST dataset")
    common.add_argument("--json", action="store_true", help="Output machine-readable JSON")

    parser = argparse.ArgumentParser(
        description="⚡ JEV Fast Codebase RAG & Deterministic File Editor",
        parents=[common],
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # indexCodebase / reindex
    p_index = subparsers.add_parser("indexCodebase", aliases=["reindexCodebase", "index"], parents=[common])
    p_index.add_argument("--force", action="store_true", help="Force reindexing all files")
    p_index.set_defaults(func=cmd_index)

    # find
    p_find = subparsers.add_parser("find", parents=[common])
    p_find.add_argument("query", help="Search query or description of intent")
    p_find.add_argument("--limit", "-l", type=int, default=5, help="Number of results")
    p_find.set_defaults(func=cmd_find)

    # expand
    p_expand = subparsers.add_parser("expand", parents=[common])
    p_expand.add_argument("ids", nargs="+", help="Node IDs to expand")
    p_expand.add_argument("--query", "-q", help="Optional query context")
    p_expand.set_defaults(func=cmd_expand)

    # outputAST
    p_ast = subparsers.add_parser("outputAST", parents=[common])
    p_ast.add_argument("target_path", help="Relative or absolute file/directory path")
    p_ast.set_defaults(func=cmd_ast)

    # listTargetFiles
    p_list = subparsers.add_parser("listTargetFiles", aliases=["classify"], parents=[common])
    p_list.add_argument("nl", help="Natural language query")
    p_list.add_argument("--classify", "-c", required=True, help="Comma-separated concepts/categories")
    p_list.add_argument("--threshold", "-t", type=float, default=0.60, help="Confidence threshold")
    p_list.set_defaults(func=cmd_classify)

    # summarize
    p_summ = subparsers.add_parser("summarize", parents=[common])
    p_summ.add_argument("--payload", help="JSON payload string")
    p_summ.add_argument("--file", "-f", help="JSON payload file")
    p_summ.set_defaults(func=cmd_summarize)

    # bulkEdit
    p_edit = subparsers.add_parser("bulkEdit", aliases=["edit"], parents=[common])
    p_edit.add_argument("--payload", help="JSON payload string")
    p_edit.add_argument("--file", "-f", help="JSON payload file")
    p_edit.set_defaults(func=cmd_edit)

    # tree / overview
    p_tree = subparsers.add_parser("tree", aliases=["overview"], parents=[common])
    p_tree.add_argument("--depth", "-d", type=int, default=1, help="Hierarchy depth limit (default: 1)")
    p_tree.set_defaults(func=cmd_tree)

    # outline
    p_outline = subparsers.add_parser("outline", parents=[common])
    p_outline.add_argument("target_path", help="Relative or absolute file/directory path")
    p_outline.set_defaults(func=cmd_outline)

    # inspect
    p_inspect = subparsers.add_parser("inspect", parents=[common])
    p_inspect.add_argument("target_path", help="Relative or absolute file path")
    p_inspect.add_argument("schema_name", help="Exact schema/type/model name")
    p_inspect.set_defaults(func=cmd_inspect)

    # deps
    p_deps = subparsers.add_parser("deps", parents=[common])
    p_deps.add_argument("target", help="File path or symbol name to trace")
    p_deps.set_defaults(func=cmd_deps)

    # memory
    p_mem = subparsers.add_parser("memory", parents=[common])
    mem_subs = p_mem.add_subparsers(dest="mem_action", required=True)

    p_mem_push = mem_subs.add_parser("push", parents=[common])
    p_mem_push.add_argument("target_path", help="File path to pin into memory")
    p_mem_push.add_argument("--reason", "-r", default="", help="Why this file is useful")
    p_mem_push.add_argument("--schemas", "-s", default="", help="Comma-separated schema names")
    p_mem_push.add_argument("--session", default="default", help="Exploration session identifier")

    p_mem_list = mem_subs.add_parser("list", parents=[common])
    p_mem_list.add_argument("--session", default="default", help="Exploration session identifier")

    p_mem_clear = mem_subs.add_parser("clear", parents=[common])
    p_mem_clear.add_argument("--session", default="default", help="Exploration session identifier")

    p_mem.set_defaults(func=cmd_memory)

    # pureAst / rawAST
    p_pure = subparsers.add_parser("pureAst", aliases=["rawAST"], parents=[common])
    p_pure.add_argument("target_path", help="Relative or absolute file path to extract")
    p_pure.add_argument("--output", "-o", help="Optional output JSON file path")
    p_pure.set_defaults(func=cmd_pure_ast)

    # diff / astDiff
    p_diff = subparsers.add_parser("diff", aliases=["astDiff"], parents=[common])
    p_diff.set_defaults(func=cmd_diff)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
