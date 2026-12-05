"""
General Agent - Inspired by Claude Code Architecture
A simplified but functional agent for general task automation.
"""

import json
import os
import re
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, TypeVar

# Try to import anthropic, handle if not installed
try:
    from anthropic import Anthropic

    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

# ============================================================================
# Tool Schema and Base Classes
# ============================================================================

T = TypeVar("T")


@dataclass
class ToolParameter:
    """Schema for a tool parameter"""

    name: str
    type: str
    description: str
    required: bool = True
    enum: Optional[List[str]] = None


@dataclass
class ToolSchema:
    """JSON Schema-like definition for tool inputs"""

    name: str
    description: str
    parameters: List[ToolParameter]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to OpenAI/Anthropic function calling format"""
        properties = {}
        required = []

        for param in self.parameters:
            prop: Dict[str, Any] = {
                "type": param.type,
                "description": param.description,
            }
            if param.enum:
                prop["enum"] = param.enum
            properties[param.name] = prop
            if param.required:
                required.append(param.name)

        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }


@dataclass
class ToolResult:
    """Result from tool execution"""

    success: bool
    data: Any
    error: Optional[str] = None

    def to_string(self) -> str:
        if self.error:
            return f"Error: {self.error}"
        if isinstance(self.data, str):
            return self.data
        return json.dumps(self.data, indent=2)


class Tool(ABC):
    """Base class for all tools"""

    def __init__(self):
        self.schema = self._define_schema()

    @abstractmethod
    def _define_schema(self) -> ToolSchema:
        """Define the tool's input schema"""
        pass

    @abstractmethod
    def execute(self, args: Dict[str, Any]) -> ToolResult:
        """Execute the tool with given arguments"""
        pass

    def is_destructive(self, args: Dict[str, Any]) -> bool:
        """Returns True if this operation is destructive (delete, overwrite)"""
        return False

    def is_read_only(self, args: Dict[str, Any]) -> bool:
        """Returns True if this operation only reads data"""
        return False


# ============================================================================
# Core Tools Implementation
# ============================================================================


class BashTool(Tool):
    """Execute bash commands"""

    DESTRUCTIVE_PATTERNS = [
        r"\brm\s+(-[rf]+\s+)?/",  # rm with root paths
        r"\bmkfs\b",
        r"\bdd\s+if=",
        r":\(\){ :|:& };:",  # fork bomb
    ]

    def _define_schema(self) -> ToolSchema:
        return ToolSchema(
            name="bash",
            description="Execute a bash command in the terminal",
            parameters=[
                ToolParameter(
                    "command", "string", "The bash command to execute", required=True
                ),
                ToolParameter(
                    "timeout",
                    "integer",
                    "Timeout in seconds (default: 60)",
                    required=False,
                ),
                ToolParameter(
                    "description",
                    "string",
                    "Description of what the command does",
                    required=False,
                ),
            ],
        )

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        command = args.get("command", "")
        timeout = args.get("timeout", 60)

        # Security check for dangerous commands
        if self._is_dangerous(command):
            return ToolResult(
                success=False,
                data=None,
                error="Command rejected for security reasons. Potentially destructive operation detected.",
            )

        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=os.getcwd(),
            )

            output = result.stdout
            if result.stderr:
                output += f"\n[stderr]\n{result.stderr}"

            return ToolResult(
                success=result.returncode == 0,
                data=output,
                error=f"Exit code: {result.returncode}"
                if result.returncode != 0
                else None,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False, data=None, error=f"Command timed out after {timeout}s"
            )
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))

    def _is_dangerous(self, command: str) -> bool:
        for pattern in self.DESTRUCTIVE_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return True
        return False

    def is_destructive(self, args: Dict[str, Any]) -> bool:
        command = args.get("command", "")
        destructive_keywords = ["rm ", "rmdir ", "del ", "format ", "mkfs", "dd "]
        return any(kw in command.lower() for kw in destructive_keywords)

    def is_read_only(self, args: Dict[str, Any]) -> bool:
        command = args.get("command", "")
        read_commands = [
            "ls",
            "cat",
            "grep",
            "find",
            "echo",
            "pwd",
            "which",
            "head",
            "tail",
            "wc",
            "ps",
        ]
        # Simple heuristic: if starts with read command and no redirection
        first_word = command.strip().split()[0] if command.strip() else ""
        return first_word in read_commands and ">" not in command


class FileReadTool(Tool):
    """Read file contents"""

    MAX_SIZE = 1024 * 1024  # 1MB limit

    def _define_schema(self) -> ToolSchema:
        return ToolSchema(
            name="file_read",
            description="Read the contents of a file",
            parameters=[
                ToolParameter(
                    "path", "string", "Path to the file to read", required=True
                ),
                ToolParameter(
                    "offset",
                    "integer",
                    "Line offset to start reading from",
                    required=False,
                ),
                ToolParameter(
                    "limit",
                    "integer",
                    "Maximum number of lines to read",
                    required=False,
                ),
            ],
        )

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        path = os.path.expanduser(args.get("path", ""))
        offset = args.get("offset", 0)
        limit = args.get("limit")

        try:
            file_path = Path(path).resolve()

            # Security: prevent directory traversal
            if not self._is_safe_path(file_path):
                return ToolResult(
                    success=False,
                    data=None,
                    error="Access denied: path outside allowed scope",
                )

            if not file_path.exists():
                return ToolResult(
                    success=False, data=None, error=f"File not found: {path}"
                )

            if file_path.stat().st_size > self.MAX_SIZE:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"File too large (> {self.MAX_SIZE} bytes)",
                )

            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()

                if offset:
                    lines = lines[offset:]
                if limit:
                    lines = lines[:limit]

                return ToolResult(success=True, data="".join(lines))

        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))

    def _is_safe_path(self, path: Path) -> bool:
        """Prevent directory traversal attacks"""
        try:
            # Resolve to absolute path
            resolved = path.resolve()
            # Allow access to current working directory and temp
            cwd = Path(os.getcwd()).resolve()
            home = Path.home().resolve()
            return str(resolved).startswith(str(cwd)) or str(resolved).startswith(
                str(home)
            )
        except Exception:
            return False

    def is_read_only(self, args: Dict[str, Any]) -> bool:
        return True


class FileWriteTool(Tool):
    """Write content to a file"""

    def _define_schema(self) -> ToolSchema:
        return ToolSchema(
            name="file_write",
            description="Write content to a file (creates or overwrites)",
            parameters=[
                ToolParameter(
                    "path", "string", "Path to the file to write", required=True
                ),
                ToolParameter(
                    "content", "string", "Content to write to the file", required=True
                ),
            ],
        )

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        path = os.path.expanduser(args.get("path", ""))
        content = args.get("content", "")

        try:
            file_path = Path(path).resolve()

            # Ensure parent directory exists
            file_path.parent.mkdir(parents=True, exist_ok=True)

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)

            return ToolResult(success=True, data=f"File written: {file_path}")
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))

    def is_destructive(self, args: Dict[str, Any]) -> bool:
        path = os.path.expanduser(args.get("path", ""))
        return os.path.exists(path)  # Overwriting is destructive


class FileEditTool(Tool):
    """Edit a file by replacing text"""

    def _define_schema(self) -> ToolSchema:
        return ToolSchema(
            name="file_edit",
            description="Edit a file by replacing specific text",
            parameters=[
                ToolParameter(
                    "path", "string", "Path to the file to edit", required=True
                ),
                ToolParameter("old_string", "string", "Text to replace", required=True),
                ToolParameter(
                    "new_string", "string", "Replacement text", required=True
                ),
            ],
        )

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        path = os.path.expanduser(args.get("path", ""))
        old_string = args.get("old_string", "")
        new_string = args.get("new_string", "")

        try:
            file_path = Path(path).resolve()

            if not file_path.exists():
                return ToolResult(
                    success=False, data=None, error=f"File not found: {path}"
                )

            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            if old_string not in content:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"String not found in file: {old_string[:50]}...",
                )

            new_content = content.replace(old_string, new_string, 1)

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(new_content)

            return ToolResult(success=True, data=f"File edited: {file_path}")
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))

    def is_destructive(self, args: Dict[str, Any]) -> bool:
        return True


class GlobTool(Tool):
    """Find files matching a pattern"""

    def _define_schema(self) -> ToolSchema:
        return ToolSchema(
            name="glob",
            description="Find files matching a glob pattern",
            parameters=[
                ToolParameter(
                    "pattern", "string", "Glob pattern (e.g., '**/*.py')", required=True
                ),
                ToolParameter(
                    "path",
                    "string",
                    "Directory to search in (default: current)",
                    required=False,
                ),
            ],
        )

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        pattern = args.get("pattern", "")
        search_path = os.path.expanduser(args.get("path", "."))

        try:
            base_path = Path(search_path).resolve()
            matches = []

            # Use rglob for ** patterns
            if "**" in pattern:
                # Simple ** glob
                parts = pattern.split("**")
                if len(parts) == 2 and parts[0] in ["", "/"]:
                    suffix = parts[1].lstrip("/")
                    for p in base_path.rglob(suffix):
                        if p.is_file():
                            matches.append(str(p.relative_to(base_path)))
            else:
                for p in base_path.glob(pattern):
                    if p.is_file():
                        matches.append(str(p.relative_to(base_path)))

            # Limit results
            if len(matches) > 100:
                matches = matches[:100]
                matches.append(f"... ({len(matches)}+ total matches)")

            return ToolResult(
                success=True, data="\n".join(matches) if matches else "No matches found"
            )
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))

    def is_read_only(self, args: Dict[str, Any]) -> bool:
        return True


class GrepTool(Tool):
    """Search for patterns in files"""

    def _define_schema(self) -> ToolSchema:
        return ToolSchema(
            name="grep",
            description="Search for a pattern in files",
            parameters=[
                ToolParameter(
                    "pattern", "string", "Regex pattern to search for", required=True
                ),
                ToolParameter(
                    "path", "string", "File or directory to search", required=True
                ),
                ToolParameter(
                    "case_sensitive", "boolean", "Case sensitive search", required=False
                ),
            ],
        )

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        pattern = args.get("pattern", "")
        search_path = os.path.expanduser(args.get("path", "."))
        case_sensitive = args.get("case_sensitive", True)

        try:
            path = Path(search_path).resolve()
            flags = 0 if case_sensitive else re.IGNORECASE
            regex = re.compile(pattern, flags)

            results = []

            if path.is_file():
                files = [path]
            else:
                files = [p for p in path.rglob("*") if p.is_file()][:50]  # Limit files

            for file_path in files:
                try:
                    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                        for i, line in enumerate(f, 1):
                            if regex.search(line):
                                rel_path = file_path.relative_to(
                                    Path(os.getcwd()).resolve()
                                )
                                results.append(f"{rel_path}:{i}: {line.rstrip()}")
                                if len(results) >= 100:  # Limit results
                                    break
                except Exception:
                    continue

                if len(results) >= 100:
                    results.append("... (results truncated)")
                    break

            return ToolResult(
                success=True, data="\n".join(results) if results else "No matches found"
            )
        except re.error as e:
            return ToolResult(
                success=False, data=None, error=f"Invalid regex pattern: {e}"
            )
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))

    def is_read_only(self, args: Dict[str, Any]) -> bool:
        return True


class WebSearchTool(Tool):
    """Search the web (simplified)"""

    def _define_schema(self) -> ToolSchema:
        return ToolSchema(
            name="web_search",
            description="Search the web for information",
            parameters=[
                ToolParameter("query", "string", "Search query", required=True),
            ],
        )

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        query = args.get("query", "")

        # Note: This is a placeholder. Real implementation would use an API like:
        # - SerpAPI
        # - DuckDuckGo API
        # - Bing Search API
        # - Custom search implementation

        return ToolResult(
            success=True,
            data=f"Web search for: '{query}'\n\nNote: To enable web search, configure an API key for a search provider like SerpAPI, DuckDuckGo, or Bing.",
        )

    def is_read_only(self, args: Dict[str, Any]) -> bool:
        return True


class AskUserTool(Tool):
    """Ask the user a question"""

    def _define_schema(self) -> ToolSchema:
        return ToolSchema(
            name="ask_user",
            description="Ask the user a question to get clarification or input",
            parameters=[
                ToolParameter(
                    "question", "string", "The question to ask", required=True
                ),
                ToolParameter(
                    "options",
                    "array",
                    "Optional list of options for the user to choose from",
                    required=False,
                ),
            ],
        )

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        question = args.get("question", "")
        options = args.get("options", [])

        print(f"\n🤔 Agent asks: {question}")
        if options:
            for i, opt in enumerate(options, 1):
                print(f"  {i}. {opt}")

        response = input("Your response: ")
        return ToolResult(success=True, data=response)

    def is_read_only(self, args: Dict[str, Any]) -> bool:
        return True


class TodoWriteTool(Tool):
    """Manage todo list for task tracking"""

    def _define_schema(self) -> ToolSchema:
        return ToolSchema(
            name="todo_write",
            description="Create or update a todo list to track tasks",
            parameters=[
                ToolParameter(
                    "todos",
                    "array",
                    "List of todo items with id, content, status, and priority",
                    required=True,
                ),
            ],
        )

    def execute(self, args: Dict[str, Any]) -> ToolResult:
        todos = args.get("todos", [])

        # Just validate and display for now
        # In a full implementation, this would integrate with a todo system
        output = ["Todo list updated:"]
        for todo in todos:
            status_icon = "✓" if todo.get("status") == "completed" else "○"
            output.append(
                f"  {status_icon} [{todo.get('priority', 'medium')}] {todo.get('content', '')}"
            )

        return ToolResult(success=True, data="\n".join(output))

    def is_read_only(self, args: Dict[str, Any]) -> bool:
        return True


# ============================================================================
# Tool Registry
# ============================================================================


class ToolRegistry:
    """Registry of available tools"""

    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool):
        """Register a tool"""
        self._tools[tool.schema.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        """Get a tool by name"""
        return self._tools.get(name)

    def list_tools(self) -> List[Tool]:
        """List all registered tools"""
        return list(self._tools.values())

    def get_schemas(self) -> List[Dict[str, Any]]:
        """Get all tool schemas for LLM function calling"""
        return [tool.schema.to_dict() for tool in self._tools.values()]


# ============================================================================
# Permission System
# ============================================================================


class PermissionManager:
    """Manages permissions for tool execution"""

    def __init__(
        self,
        auto_approve_readonly: bool = True,
        auto_approve_non_destructive: bool = False,
    ):
        self.auto_approve_readonly = auto_approve_readonly
        self.auto_approve_non_destructive = auto_approve_non_destructive
        self.approved_commands: set = set()

    def check_permission(self, tool: Tool, args: Dict[str, Any]) -> bool:
        """Check if tool execution is permitted"""

        # Always allow read-only tools
        if tool.is_read_only(args) and self.auto_approve_readonly:
            return True

        # Check if destructive
        if tool.is_destructive(args):
            command_str = f"{tool.schema.name}:{json.dumps(args, sort_keys=True)}"
            if command_str in self.approved_commands:
                return True

            # Ask for permission
            print("\n⚠️  Permission required for destructive operation:")
            print(f"   Tool: {tool.schema.name}")
            print(f"   Args: {json.dumps(args, indent=2)}")

            response = input("Allow? (y/n/always): ").strip().lower()

            if response == "always":
                self.approved_commands.add(command_str)
                return True
            return response == "y" or response == "yes"

        # Non-destructive write operations
        if self.auto_approve_non_destructive:
            return True

        # Default: ask
        print("\n🤔 Permission required:")
        print(f"   Tool: {tool.schema.name}")
        print(f"   Args: {json.dumps(args, indent=2)}")

        response = input("Allow? (y/n): ").strip().lower()
        return response == "y" or response == "yes"


# ============================================================================
# LLM Provider Interface
# ============================================================================


class LLMProvider(ABC):
    """Abstract base for LLM providers"""

    @abstractmethod
    def complete(
        self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Send messages to LLM and get response with potential tool calls"""
        pass


class AnthropicLLMProvider(LLMProvider):
    """Anthropic Claude API provider"""

    def __init__(
        self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022"
    ):
        if not HAS_ANTHROPIC:
            raise ImportError(
                "anthropic package not installed. Run: pip install anthropic"
            )

        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Anthropic API key required. Set ANTHROPIC_API_KEY env var or pass api_key."
            )

        self.model = model
        self.client = Anthropic(api_key=self.api_key)

    def complete(
        self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Send messages to Claude and get response with potential tool calls"""

        # Convert messages to Anthropic format
        anthropic_messages = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")

            if role == "user":
                anthropic_messages.append({"role": "user", "content": content})
            elif role == "assistant":
                # Handle assistant messages with tool calls
                tool_calls = msg.get("tool_calls", [])
                if tool_calls:
                    # Convert tool calls to content blocks
                    content_blocks = []
                    if content:
                        content_blocks.append({"type": "text", "text": content})
                    for tc in tool_calls:
                        content_blocks.append(
                            {
                                "type": "tool_use",
                                "id": tc.get("id", f"tool_{hash(json.dumps(tc))}"),
                                "name": tc.get("name"),
                                "input": tc.get("arguments", {}),
                            }
                        )
                    anthropic_messages.append(
                        {"role": "assistant", "content": content_blocks}
                    )
                else:
                    anthropic_messages.append({"role": "assistant", "content": content})
            elif role == "tool":
                # Tool result messages
                anthropic_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.get("tool_use_id"),
                                "content": content,
                            }
                        ],
                    }
                )

        # Convert tools to Anthropic format
        anthropic_tools = []
        for tool in tools:
            anthropic_tools.append(
                {
                    "name": tool["name"],
                    "description": tool["description"],
                    "input_schema": tool["parameters"],
                }
            )

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                messages=anthropic_messages,
                tools=anthropic_tools if anthropic_tools else None,
            )

            # Parse response
            content_text = ""
            tool_calls = []

            for block in response.content:
                if block.type == "text":
                    content_text += block.text
                elif block.type == "tool_use":
                    tool_calls.append(
                        {"id": block.id, "name": block.name, "arguments": block.input}
                    )

            return {
                "content": content_text,
                "tool_calls": tool_calls if tool_calls else None,
            }

        except Exception as e:
            return {"content": "", "tool_calls": None, "error": str(e)}


class MockLLMProvider(LLMProvider):
    """Mock provider for testing - echoes back or uses predefined responses"""

    def complete(
        self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Simple echo response for testing"""
        last_message = messages[-1].get("content", "") if messages else ""

        return {
            "content": f"Mock response to: {last_message[:50]}...",
            "tool_calls": None,
        }


# ============================================================================
# Agent Core
# ============================================================================


class Agent:
    """Main agent class that orchestrates tool use and LLM interaction"""

    def __init__(
        self, llm_provider: LLMProvider, permission_manager: PermissionManager
    ):
        self.llm = llm_provider
        self.permissions = permission_manager
        self.tools = ToolRegistry()
        self.messages: List[Dict[str, Any]] = []
        self.max_iterations = 20  # Prevent infinite loops

        # Register default tools
        self._register_default_tools()

    def _register_default_tools(self):
        """Register the default set of tools"""
        self.tools.register(BashTool())
        self.tools.register(FileReadTool())
        self.tools.register(FileWriteTool())
        self.tools.register(FileEditTool())
        self.tools.register(GlobTool())
        self.tools.register(GrepTool())
        self.tools.register(WebSearchTool())
        self.tools.register(AskUserTool())
        self.tools.register(TodoWriteTool())

    def run(self, user_input: str) -> str:
        """Run the agent with user input"""
        # Add user message
        self.messages.append({"role": "user", "content": user_input})

        iteration = 0

        while iteration < self.max_iterations:
            iteration += 1

            # Get tool schemas for LLM
            tool_schemas = self.tools.get_schemas()

            # Get LLM response
            response = self.llm.complete(self.messages, tool_schemas)

            # Check for errors
            if "error" in response:
                error_msg = f"LLM Error: {response['error']}"
                self.messages.append({"role": "assistant", "content": error_msg})
                return error_msg

            # Check for tool calls
            tool_calls = response.get("tool_calls", [])

            if not tool_calls:
                # No tool calls, return the content
                content = response.get("content", "")
                self.messages.append({"role": "assistant", "content": content})
                return content

            # Add assistant message with tool calls
            assistant_msg = {
                "role": "assistant",
                "content": response.get("content", ""),
                "tool_calls": tool_calls,
            }
            self.messages.append(assistant_msg)

            # Execute tool calls and add results
            for tool_call in tool_calls:
                tool_name = tool_call.get("name")
                tool_args = tool_call.get("arguments", {})
                tool_id = tool_call.get("id", f"tool_{hash(json.dumps(tool_call))}")

                result = self._execute_tool(tool_name, tool_args)

                # Add tool result as tool role message with tool_use_id
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_use_id": tool_id,
                        "name": tool_name,
                        "content": result.to_string(),
                    }
                )

        return "Max iterations reached"

    def _execute_tool(self, tool_name: str, args: Dict[str, Any]) -> ToolResult:
        """Execute a tool with permission check"""
        tool = self.tools.get(tool_name)

        if not tool:
            return ToolResult(
                success=False, data=None, error=f"Unknown tool: {tool_name}"
            )

        # Check permission
        if not self.permissions.check_permission(tool, args):
            return ToolResult(
                success=False, data=None, error="Permission denied by user"
            )

        # Execute
        return tool.execute(args)

    def reset(self):
        """Reset the conversation history"""
        self.messages = []


# ============================================================================
# Main Entry Point
# ============================================================================


def main():
    """Example usage of the General Agent"""

    print("=" * 60)
    print("General Agent - Task Automation Assistant")
    print("=" * 60)
    print()
    print("Available tools:")
    print("  - bash: Execute shell commands")
    print("  - file_read: Read file contents")
    print("  - file_write: Write/create files")
    print("  - file_edit: Edit files by replacing text")
    print("  - glob: Find files by pattern")
    print("  - grep: Search file contents")
    print("  - web_search: Search the web (requires API setup)")
    print("  - ask_user: Ask for user input")
    print("  - todo_write: Manage todo lists")
    print()

    # Create agent with Anthropic LLM
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key and HAS_ANTHROPIC:
        llm = AnthropicLLMProvider(api_key=api_key)
        print("Using Anthropic Claude API")
    else:
        llm = MockLLMProvider()
        if not HAS_ANTHROPIC:
            print("Note: anthropic package not installed. Using mock provider.")
            print("Install with: pip install anthropic")
        elif not api_key:
            print("Note: ANTHROPIC_API_KEY not set. Using mock provider.")

    permissions = PermissionManager(auto_approve_readonly=True)
    agent = Agent(llm, permissions)

    print("Agent initialized. Type 'quit' to exit, 'reset' to clear history.")
    print()

    while True:
        try:
            user_input = input("You: ").strip()

            if user_input.lower() in ["quit", "exit", "q"]:
                break

            if user_input.lower() == "reset":
                agent.reset()
                print("Conversation history cleared.")
                continue

            if not user_input:
                continue

            print("\nAgent thinking...")
            response = agent.run(user_input)
            print(f"\nAgent: {response}\n")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
