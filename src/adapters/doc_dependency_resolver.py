# src/adapters/doc_dependency_resolver.py
import os
import re
from src.domain.ports import IDependencyResolver

KNOWN_DOCS: dict[str, str] = {
    "pydantic": "https://docs.pydantic.dev",
    "logfire": "https://docs.pydantic.dev/logfire",
    "rich": "https://rich.readthedocs.io",
    "effect": "https://effect.website/docs",
    "@effect/schema": "https://effect.website/docs/schema",
    "@stripe/stripe-node": "https://www.npmjs.com/package/@stripe/stripe-node",
    "stripe": "https://stripe.com/docs/api",
    "react": "https://react.dev",
    "next": "https://nextjs.org/docs",
    "express": "https://expressjs.com",
    "fastapi": "https://fastapi.tiangolo.com",
    "torch": "https://pytorch.org/docs",
    "transformers": "https://huggingface.co/docs/transformers",
    "laya": "https://github.com/convaiinnovations/laya",
}

class DocDependencyResolver(IDependencyResolver):
    def __init__(self, root_dir: str = "."):
        self.root_dir = os.path.abspath(root_dir)

    def resolve(self, raw_import: str, file_path: str) -> str:
        clean = raw_import.strip("'\" \t\r\n")

        # Check known registry first
        if clean in KNOWN_DOCS:
            return KNOWN_DOCS[clean]

        # Extract base package name if importing subpath (e.g. '@stripe/stripe-node/dist' or 'pydantic.v1')
        match = re.match(r"^(@[a-zA-Z0-9_\-\.]+\/[a-zA-Z0-9_\-\.]+|[a-zA-Z0-9_\-]+)", clean)
        base_pkg = match.group(1) if match else clean

        if base_pkg in KNOWN_DOCS:
            return KNOWN_DOCS[base_pkg]

        # Relative import: resolve to repository relative path with leading slash
        if clean.startswith("."):
            full_source = os.path.join(self.root_dir, file_path.lstrip("/\\"))
            dir_name = os.path.dirname(full_source)
            resolved = os.path.normpath(os.path.join(dir_name, clean))
            rel = os.path.relpath(resolved, self.root_dir)
            return f"/{rel}" if not rel.startswith("/") else rel

        # External package (node_modules / pip)
        if clean.startswith("@"):
            return f"https://www.npmjs.com/package/{base_pkg}"
        elif "/" in clean and not clean.startswith(("/", ".")):
            return f"https://www.npmjs.com/package/{base_pkg}"
        else:
            # Check if file has ts/js extension
            if file_path.endswith((".ts", ".tsx", ".js", ".jsx")):
                return f"https://www.npmjs.com/package/{base_pkg}"
            else:
                return f"https://pypi.org/project/{base_pkg}"
