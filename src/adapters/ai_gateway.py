# src/adapters/ai_gateway.py
import re
from src.domain.ports import IAIGateway

class FastLocalAIGateway(IAIGateway):
    """Ultra-fast local summary gateway extracting module intent from AST context and comments."""

    def summarize(
        self,
        nl: str,
        path: str,
        content: str,
        prompt: str,
    ) -> tuple[str, str]:
        lines = content.splitlines()

        # Find primary module name (class or first function)
        class_match = re.search(r"^(?:export\s+)?(?:default\s+)?class\s+([A-Za-z0-9_]+)", content, re.MULTILINE)
        func_match = re.search(r"^(?:export\s+)?(?:async\s+)?(?:def|function)\s+([A-Za-z0-9_]+)", content, re.MULTILINE)

        if class_match:
            mod_name = class_match.group(1)
        elif func_match:
            mod_name = func_match.group(1)
        else:
            mod_name = path.split("/")[-1].split(".")[0]

        # Extract docstring or comment if present
        doc_match = re.search(r'"""(.*?)"""|\/\*\*(.*?)\*\/', content, re.DOTALL)
        if doc_match:
            doc = (doc_match.group(1) or doc_match.group(2)).strip().replace("\n", " ")
            desc = f"{mod_name}: {doc[:160]}"
        else:
            # Construct high-signal description
            desc = f"Module '{mod_name}' responsible for {mod_name.lower()} state and operations"

        return mod_name, desc
