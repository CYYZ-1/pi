# Pi Python - AI Agent Toolkit

Python port of [earendil-works/pi](https://github.com/earendil-works/pi) — an AI agent toolkit featuring:

- **pi_ai**: Unified multi-provider LLM API (OpenAI, Anthropic, Google, DeepSeek, etc.)
- **pi_agent_core**: Agent runtime with tool calling and state management
- **pi_tui**: Terminal UI library with differential rendering
- **pi_coding_agent**: Interactive coding agent CLI

## Installation

```bash
pip install -e .
```

## Quick Start

```bash
# Set your API key
export ANTHROPIC_API_KEY=sk-ant-...

# Run the coding agent
pi
```

## Architecture

```
packages/
├── pi_ai/              # Unified LLM API
│   ├── src/
│   │   ├── types.py    # Core types (Message, Model, Tool, etc.)
│   │   ├── api/        # Provider API implementations
│   │   ├── providers/  # Provider factories & registry
│   │   ├── auth/       # Authentication & credential management
│   │   └── utils/      # Event stream, token counting, etc.
├── pi_agent_core/      # Agent runtime
│   ├── src/
│   │   ├── agent.py    # Agent class with event-driven loop
│   │   ├── agent_loop.py  # Core agent loop logic
│   │   └── types.py    # Agent-specific types
├── pi_tui/             # Terminal UI
│   ├── src/
│   │   ├── tui.py      # Main TUI container
│   │   ├── terminal.py # Terminal abstraction
│   │   └── components/ # UI components
├── pi_coding_agent/    # Coding agent CLI
│   ├── src/
│   │   ├── cli.py      # CLI entry point
│   │   ├── core/       # Core agent logic
│   │   ├── tools/      # Built-in tools (read, write, edit, bash)
│   │   └── modes/      # Interactive, print, JSON, RPC modes
```

## Supported Providers

| Provider | API | Status |
|----------|-----|--------|
| Anthropic | Messages API | ✅ |
| OpenAI | Chat Completions | ✅ |
| Google | Generative AI | ✅ |
| DeepSeek | Chat Completions | ✅ |
| OpenRouter | OpenAI-compatible | ✅ |
| Ollama | OpenAI-compatible | ✅ |
| Azure OpenAI | Chat Completions | 🔄 |
| AWS Bedrock | Converse Stream | 🔄 |
| Mistral | Conversations | 🔄 |

## License

MIT
