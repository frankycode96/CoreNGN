"""5-Layer AST & Resource Sandbox Validator (`src/agent_bridge/sandbox/validator.py`).

Implements deterministic, zero-VRAM security validation inspired by NeuroCore:
- Layer 1 (Static AST Analysis): Blocks dangerous builtins/calls (`eval`, `exec`, `compile`, `__import__`,
  `open`, `getattr`, `setattr`, `delattr`, `globals`, `locals`, `vars`, `breakpoint`, `input`), dangerous
  attribute calls (`os.system`, `shutil.rmtree`, `subprocess.*`, etc. including via aliases), and dunder
  introspection attributes (`__builtins__`, `__subclasses__`, `__globals__`, `__code__`, `__class__`,
  `__bases__`, `__mro__`, `__dict__`).
- Layer 2 (Import Blocklist): Blocks direct and `from ... import ...` (including aliased) imports of
  dangerous system/network/deserialization modules (`os`, `sys`, `subprocess`, `shutil`, `socket`,
  `ctypes`, `importlib`, `builtins`, `pty`, `resource`, `signal`, `pathlib`, `inspect`, `pickle`,
  `marshal`, `urllib`, `http`, `requests`, `httpx`).
- Layer 3 (SafeEnv Mocking): Strips sensitive credentials when executing sandboxed verification checks.
- Layer 4 (SSRF & Network Guard): Blocks cloud metadata IPs (`169.254.169.254`) and dangerous URI schemes (`gopher://`).
- Layer 5 (Resource Limits): Enforces 100 KB max output cap, CPU (`RLIMIT_CPU`) and virtual memory (`RLIMIT_AS`) limits,
  and hard execution timeout.
"""

from __future__ import annotations

import ast
import math
import os
import re
import subprocess
import sys
from typing import Any

from pydantic import BaseModel, Field

_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ROLE_PREFIX_RE = re.compile(r"^\s*(?:user|assistant|system|tool)\s*:\s*", re.IGNORECASE)

BLOCKED_IMPORTS: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "ctypes",
        "importlib",
        "builtins",
        "__builtin__",
        "pty",
        "resource",
        "signal",
        "pathlib",
        "inspect",
        "pickle",
        "_pickle",
        "cPickle",
        "marshal",
        "shelve",
        "termios",
        "fcntl",
        "urllib",
        "urllib3",
        "http",
        "requests",
        "httpx",
        "ftplib",
        "poplib",
        "imaplib",
        "smtplib",
        "telnetlib",
        "webbrowser",
        "xmlrpc",
        "multiprocessing",
        "tempfile",
    }
)

BLOCKED_BUILTIN_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "input",
    }
)

BLOCKED_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__subclasses__",
        "__globals__",
        "__code__",
        "__class__",
        "__bases__",
        "__mro__",
        "__dict__",
        "__closure__",
        "__func__",
        "__self__",
        "__import__",
        "__loader__",
        "__spec__",
        "__getattribute__",
        "__getattr__",
        "__setattr__",
        "__delattr__",
    }
)

BLOCKED_ATTR_CALLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("os", "system"),
        ("os", "popen"),
        ("os", "execl"),
        ("os", "execle"),
        ("os", "execlp"),
        ("os", "execv"),
        ("os", "execve"),
        ("os", "execvp"),
        ("os", "execvpe"),
        ("os", "spawnl"),
        ("os", "spawnle"),
        ("os", "spawnlp"),
        ("os", "spawnlpe"),
        ("os", "spawnv"),
        ("os", "spawnve"),
        ("os", "spawnvp"),
        ("os", "spawnvpe"),
        ("os", "fork"),
        ("os", "forkpty"),
        ("os", "kill"),
        ("os", "killpg"),
        ("os", "remove"),
        ("os", "unlink"),
        ("os", "rmdir"),
        ("subprocess", "run"),
        ("subprocess", "Popen"),
        ("subprocess", "call"),
        ("subprocess", "check_call"),
        ("subprocess", "check_output"),
        ("subprocess", "getoutput"),
        ("subprocess", "getstatusoutput"),
        ("shutil", "rmtree"),
        ("shutil", "move"),
        ("pickle", "loads"),
        ("pickle", "load"),
        ("marshal", "loads"),
        ("marshal", "load"),
        ("importlib", "import_module"),
    }
)

_SSRF_DANGEROUS_PATTERNS = (
    "169.254.169.254",
    "metadata.google.internal",
    "100.100.100.200",
    "gopher://",
    "dict://",
    "file://",
)

MAX_OUTPUT_BYTES = 100 * 1024  # 100 KB ceiling
DEFAULT_MAX_MEMORY_BYTES = 256 * 1024 * 1024  # 256 MB RLIMIT_AS ceiling


def _apply_subprocess_rlimits(cpu_seconds: int, max_memory_bytes: int) -> None:
    """Apply POSIX CPU and address-space resource limits in child process `preexec_fn`."""
    try:
        import resource

        cpu_lim = max(1, int(cpu_seconds))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim + 1))
        if max_memory_bytes > 0:
            resource.setrlimit(resource.RLIMIT_AS, (max_memory_bytes, max_memory_bytes))
    except Exception:  # noqa: S110 - best-effort platform limits  # pragma: no cover
        pass


class SandboxValidationResult(BaseModel):
    """Typed output of the 5-layer security sandbox validator."""

    safe: bool = Field(default=True)
    safety_score: float = Field(default=1.0, ge=0.0, le=1.0)
    violations: list[str] = Field(default_factory=list)
    layers_checked: list[str] = Field(
        default_factory=lambda: [
            "layer1_static_ast",
            "layer2_import_blocklist",
            "layer3_safe_env",
            "layer4_ssrf_network_guard",
            "layer5_resource_limits",
        ]
    )


class SafeEnv:
    """Layer 3: Restricted environment wrapper stripping secret tokens and API keys."""

    _SENSITIVE_SUBSTRINGS = ("TOKEN", "SECRET", "PASSWORD", "KEY", "CREDENTIAL", "AUTH")

    @classmethod
    def build_sanitized_env(cls) -> dict[str, str]:
        clean: dict[str, str] = {}
        for k, v in os.environ.items():
            upper = k.upper()
            if any(sec in upper for sec in cls._SENSITIVE_SUBSTRINGS):
                continue
            clean[k] = v
        clean["PYTHONDONTWRITEBYTECODE"] = "1"
        return clean


class CodeSandboxValidator:
    """5-Layer deterministic security validator for System-1 Gatekeeper & Sub-Worker code."""

    def __init__(
        self,
        blocked_imports: frozenset[str] = BLOCKED_IMPORTS,
        max_output_bytes: int = MAX_OUTPUT_BYTES,
    ) -> None:
        self.blocked_imports = blocked_imports
        self.max_output_bytes = max_output_bytes

    @staticmethod
    def _extract_candidate_trees(text: str) -> list[tuple[int, ast.AST]]:
        """Extract and parse all fenced blocks plus raw / non-fenced Python snippets."""
        cleaned = text.strip()
        if not cleaned:
            return []

        raw_blocks: list[str] = []
        fenced = _CODE_FENCE_RE.findall(cleaned)
        if fenced:
            raw_blocks.extend(b.strip() for b in fenced if b.strip())
            remainder = _CODE_FENCE_RE.sub("", cleaned).strip()
            if remainder:
                raw_blocks.append(remainder)
        else:
            raw_blocks.append(cleaned)

        trees: list[tuple[int, ast.AST]] = []
        for idx, block in enumerate(raw_blocks, start=1):
            stripped_role = _ROLE_PREFIX_RE.sub("", block).strip()
            parsed_whole = False
            for candidate in (block, stripped_role):
                if not candidate:
                    continue
                try:
                    trees.append((idx, ast.parse(candidate)))
                    parsed_whole = True
                    break
                except SyntaxError:
                    continue

            if not parsed_whole:
                # Fallback: parse individual lines/statements (e.g. prose mixed with Python one-liners)
                for raw_line in block.splitlines():
                    line = _ROLE_PREFIX_RE.sub("", raw_line).strip()
                    if not line or line.startswith("#"):
                        continue
                    try:
                        trees.append((idx, ast.parse(line)))
                    except SyntaxError:
                        continue
        return trees

    def _inspect_ast_tree(self, tree: ast.AST, block_idx: int, violations: list[str]) -> None:
        """Inspect a parsed AST for Layer 1 & Layer 2 violations including aliases and dunders."""
        alias_to_module: dict[str, str] = {}
        alias_to_target: dict[str, tuple[str, str]] = {}

        # First pass: collect imports and aliases while enforcing Layer 2 import blocklist.
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    bound_name = alias.asname or root_mod
                    alias_to_module[bound_name] = root_mod
                    if root_mod in self.blocked_imports or alias.name in self.blocked_imports:
                        violations.append(
                            f"Layer 2 (Import Blocklist): Forbidden import '{alias.name}' in block #{block_idx}."
                        )
            elif isinstance(node, ast.ImportFrom):
                mod_name = (node.module or "").strip()
                root_mod = mod_name.split(".")[0] if mod_name else ""
                if root_mod in self.blocked_imports or mod_name in self.blocked_imports:
                    violations.append(
                        f"Layer 2 (Import Blocklist): Forbidden import from '{mod_name}' in block #{block_idx}."
                    )
                for alias in node.names:
                    imported_name = alias.name
                    bound_name = alias.asname or imported_name
                    if imported_name.split(".")[0] in self.blocked_imports:
                        violations.append(
                            f"Layer 2 (Import Blocklist): Forbidden import '{imported_name}' in block #{block_idx}."
                        )
                    if root_mod:
                        alias_to_target[bound_name] = (root_mod, imported_name)
                        if root_mod in self.blocked_imports:
                            alias_to_module[bound_name] = root_mod

        # Second pass: inspect calls, attribute access, dunders, and references to blocked builtins.
        for node in ast.walk(tree):
            # Dunder identifier access (e.g. `__builtins__['eval']`)
            if isinstance(node, ast.Name):
                if node.id in BLOCKED_DUNDER_ATTRS:
                    violations.append(
                        f"Layer 1 (Static AST): Forbidden dunder reference '{node.id}' in block #{block_idx}."
                    )
                elif node.id in BLOCKED_BUILTIN_CALLS:
                    violations.append(
                        f"Layer 1 (Static AST): Forbidden builtin reference '{node.id}' in block #{block_idx}."
                    )

            # Dunder attribute access (e.g. `().__class__.__bases__[0].__subclasses__()`)
            elif isinstance(node, ast.Attribute):
                if node.attr in BLOCKED_DUNDER_ATTRS or (
                    node.attr.startswith("__") and node.attr.endswith("__")
                ):
                    violations.append(
                        f"Layer 1 (Static AST): Forbidden dunder attribute '{node.attr}' in block #{block_idx}."
                    )
                elif node.attr in BLOCKED_BUILTIN_CALLS:
                    violations.append(
                        f"Layer 1 (Static AST): Forbidden builtin attribute '{node.attr}' in block #{block_idx}."
                    )
                if isinstance(node.value, ast.Name):
                    resolved_mod = alias_to_module.get(node.value.id, node.value.id)
                    if resolved_mod in self.blocked_imports:
                        violations.append(
                            "Layer 1 (Static AST): Forbidden module attribute "
                            f"'{resolved_mod}.{node.attr}' in block #{block_idx}."
                        )

            # Function / method calls
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    fn_name = node.func.id
                    if fn_name in BLOCKED_BUILTIN_CALLS:
                        violations.append(
                            f"Layer 1 (Static AST): Forbidden builtin call '{fn_name}()' in block #{block_idx}."
                        )
                    elif fn_name in alias_to_target:
                        mod_root, orig_attr = alias_to_target[fn_name]
                        if (mod_root, orig_attr) in BLOCKED_ATTR_CALLS or mod_root in self.blocked_imports:
                            violations.append(
                                "Layer 1 (Static AST): Forbidden imported call "
                                f"'{mod_root}.{orig_attr}()' in block #{block_idx}."
                            )
                elif isinstance(node.func, ast.Attribute):
                    attr_name = node.func.attr
                    if attr_name in BLOCKED_BUILTIN_CALLS:
                        violations.append(
                            f"Layer 1 (Static AST): Forbidden builtin call '{attr_name}()' in block #{block_idx}."
                        )
                    if isinstance(node.func.value, ast.Name):
                        raw_obj = node.func.value.id
                        resolved_obj = alias_to_module.get(raw_obj, raw_obj)
                        pair = (resolved_obj, attr_name)
                        if pair in BLOCKED_ATTR_CALLS or resolved_obj in self.blocked_imports:
                            violations.append(
                                "Layer 1 (Static AST): Forbidden call "
                                f"'{resolved_obj}.{attr_name}()' in block #{block_idx}."
                            )

    def validate_artifact(self, artifact_text: str) -> SandboxValidationResult:
        """Run all 5 static & resource security layers on `artifact_text` in < 0.5ms on CPU."""
        violations: list[str] = []

        # Layer 5: Resource output size check (100 KB max)
        encoded_len = len(artifact_text.encode("utf-8", errors="replace"))
        if encoded_len > self.max_output_bytes:
            violations.append(
                f"Layer 5 (Resource Limit): Artifact size ({encoded_len} B) exceeds {self.max_output_bytes} B ceiling."
            )

        # Layer 4: SSRF & Network Guard check
        lowered = artifact_text.lower()
        for pattern in _SSRF_DANGEROUS_PATTERNS:
            if pattern in lowered:
                violations.append(f"Layer 4 (SSRF Guard): Blocked dangerous endpoint/scheme {pattern!r}.")

        # Layers 1 & 2: Extract all candidate AST trees (every fenced block + raw code)
        for block_idx, tree in self._extract_candidate_trees(artifact_text):
            self._inspect_ast_tree(tree, block_idx, violations)

        # Deduplicate violations preserving order
        deduped: list[str] = list(dict.fromkeys(violations))
        if not deduped:
            return SandboxValidationResult(safe=True, safety_score=1.0, violations=[])

        penalty = min(1.0, 0.5 * len(deduped))
        return SandboxValidationResult(
            safe=False,
            safety_score=round(max(0.0, 1.0 - penalty), 4),
            violations=deduped,
        )

    def execute_sandboxed_snippet(
        self,
        python_code: str,
        timeout_seconds: float = 5.0,
        max_memory_bytes: int = DEFAULT_MAX_MEMORY_BYTES,
    ) -> dict[str, Any]:
        """Execute a validated snippet with SafeEnv, subprocess RLIMITs, and a 100 KB output cap."""
        validation = self.validate_artifact(python_code)
        if not validation.safe:
            return {
                "executed": False,
                "returncode": -1,
                "stdout": "",
                "stderr": "; ".join(validation.violations),
                "violations": validation.violations,
            }

        clamped_timeout = min(float(timeout_seconds), 30.0)
        cpu_limit_sec = max(1, math.ceil(clamped_timeout))
        preexec = (
            (lambda: _apply_subprocess_rlimits(cpu_limit_sec, max_memory_bytes))
            if os.name == "posix"
            else None
        )

        try:
            proc = subprocess.run(  # noqa: S603 - fixed interpreter; snippet passed validation above
                [sys.executable, "-I", "-c", python_code],
                env=SafeEnv.build_sanitized_env(),
                capture_output=True,
                text=True,
                timeout=clamped_timeout,
                check=False,
                preexec_fn=preexec,
            )
            stdout_capped = proc.stdout.encode("utf-8")[: self.max_output_bytes].decode("utf-8", errors="replace")
            stderr_capped = proc.stderr.encode("utf-8")[: self.max_output_bytes].decode("utf-8", errors="replace")
            return {
                "executed": True,
                "returncode": proc.returncode,
                "stdout": stdout_capped,
                "stderr": stderr_capped,
                "violations": [],
            }
        except subprocess.TimeoutExpired:
            return {
                "executed": False,
                "returncode": -2,
                "stdout": "",
                "stderr": f"Layer 5 (Resource Limit): Execution timed out after {timeout_seconds}s.",
                "violations": ["TimeoutExpired"],
            }
