"""CLI entry point for the Pi coding agent.

Usage:
    pi                          # Interactive mode
    pi "do something"           # Print mode with prompt
    pi --json "do something"    # JSON output mode
    pi --model anthropic:claude-sonnet-4-20250514  # Specify model
    pi --help                   # Show help
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from typing import Any

from pi_ai.types import ThinkingLevel
from pi_ai.models import get_model, list_models


def _parse_model_string(model_str: str) -> tuple[str, str]:
    """Parse a model string like 'anthropic:claude-sonnet-4-20250514'."""
    if ":" in model_str:
        provider, model_id = model_str.split(":", 1)
        return provider, model_id
    # Try to find by model ID alone
    for model in list_models():
        if model.id == model_str:
            return model.provider, model.id
    # Default to anthropic
    return "anthropic", model_str


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="pi",
        description="Pi Python - Interactive coding agent",
    )

    parser.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="Prompt to send to the agent (non-interactive mode if provided)",
    )

    parser.add_argument(
        "--model", "-m",
        default=None,
        help="Model to use (format: provider:model-id, e.g., anthropic:claude-sonnet-4-20250514)",
    )

    parser.add_argument(
        "--json", "-j",
        action="store_true",
        default=False,
        help="Output in JSON format (non-interactive mode only)",
    )

    parser.add_argument(
        "--thinking", "-t",
        choices=["off", "minimal", "low", "medium", "high"],
        default="off",
        help="Thinking/reasoning level for the model",
    )

    parser.add_argument(
        "--system-prompt", "-s",
        default=None,
        help="Custom system prompt",
    )

    parser.add_argument(
        "--working-dir", "-d",
        default=None,
        help="Working directory for the agent",
    )

    parser.add_argument(
        "--list-models",
        action="store_true",
        default=False,
        help="List available models and exit",
    )

    parser.add_argument(
        "--serve",
        action="store_true",
        default=False,
        help="Start the API server instead of the CLI agent",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for the API server (default: 8000, used with --serve)",
    )

    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host for the API server (default: 0.0.0.0, used with --serve)",
    )

    parser.add_argument(
        "--reload",
        action="store_true",
        default=False,
        help="Enable auto-reload for the API server (used with --serve)",
    )

    parser.add_argument(
        "--version", "-v",
        action="version",
        version="pi-python 0.1.0",
    )

    return parser


def main() -> None:
    """Main entry point for the Pi CLI."""
    parser = _build_parser()
    args = parser.parse_args()

    # List models
    if args.list_models:
        from rich.console import Console
        console = Console()
        console.print("[bold]Available Models:[/]")
        current_provider = None
        for model in list_models():
            if model.provider != current_provider:
                current_provider = model.provider
                console.print(f"\n[bold cyan]{current_provider}[/]")
            console.print(f"  {model.id} - {model.name}")
        return

    # Start API server
    if args.serve:
        import uvicorn
        print(f"Starting Pi API server on {args.host}:{args.port}")
        if args.reload:
            print("Auto-reload enabled")
        uvicorn.run(
            "pi_api.app:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return

    # Resolve model
    model = None
    if args.model:
        provider, model_id = _parse_model_string(args.model)
        try:
            model = get_model(provider, model_id)
        except KeyError:
            print(f"Error: Model not found: {args.model}", file=sys.stderr)
            print("Use --list-models to see available models.", file=sys.stderr)
            sys.exit(1)

    # Resolve thinking level
    thinking_level = ThinkingLevel(args.thinking)

    # Resolve working directory
    working_dir = args.working_dir or os.getcwd()

    # Create the coding agent
    from pi_coding_agent.core import CodingAgent

    try:
        agent = CodingAgent(
            model=model,
            system_prompt=args.system_prompt,
            working_dir=working_dir,
            thinking_level=thinking_level,
        )
    except Exception as e:
        print(f"Error initializing agent: {e}", file=sys.stderr)
        print("Make sure you have set the appropriate API key:", file=sys.stderr)
        print("  export ANTHROPIC_API_KEY=sk-ant-...", file=sys.stderr)
        print("  export OPENAI_API_KEY=sk-...", file=sys.stderr)
        print("  export GOOGLE_API_KEY=...", file=sys.stderr)
        sys.exit(1)

    # Run in appropriate mode
    if args.prompt:
        # Non-interactive mode
        from pi_coding_agent.modes.print_mode import PrintMode
        mode = PrintMode(agent, json_output=args.json)

        try:
            result = asyncio.run(mode.run(args.prompt))
            if args.json and isinstance(result, dict):
                import json
                print(json.dumps(result, indent=2))
        except KeyboardInterrupt:
            pass
    else:
        # Interactive mode
        from pi_coding_agent.modes.interactive import InteractiveMode
        mode = InteractiveMode(agent)

        try:
            asyncio.run(mode.run())
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
