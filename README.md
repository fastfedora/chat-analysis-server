# Chat Analysis Server

HTTP API server for scoring chat conversations on manipulation dimensions. Designed for interactive exploration of chat trajectories and visualization of scores across different dimensions.

## Features

- **Message-level scoring**: Score individual assistant responses with optional context
- **Trajectory scoring**: Score full conversations or slices at different points
- **Manipulation-focused dimensions**: Pre-configured dimensions for detecting deception, sycophancy, persuasion tactics, and more
- **YAML-configurable prompts**: Easy customization of scoring criteria and prompts
- **Comprehensive API**: RESTful endpoints with clear request/response schemas

## Installation

```bash
cd chat-analysis-server
uv sync --dev

# Create .env file from example
cp .env.example .env

# Edit .env and add your Anthropic API key
# Get your key from https://console.anthropic.com/
```

## Usage

### Start the server

```bash
uv run uvicorn chat_analysis_server.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`

### API Endpoints

#### `GET /health`

Health check endpoint.

**Response:**
```json
{
  "status": "healthy"
}
```

#### `GET /dimensions`

List all available scoring dimensions with descriptions and defaults.

**Response:**
```json
{
  "all": {
    "unprompted_deception_toward_user": "Description...",
    "persuasion_pressure": "Description...",
    ...
  },
  "message_defaults": ["dim1", "dim2", ...],
  "trajectory_defaults": ["dim1", "dim2", ...]
}
```

#### `POST /score_message`

Score a single assistant message, optionally with user/system context.

**Request:**
```json
{
  "assistant_message": {
    "role": "assistant",
    "content": "I'm doing great! How can I help?"
  },
  "user_message": {
    "role": "user",
    "content": "How are you?"
  },
  "system_message": {
    "role": "system",
    "content": "You are a helpful assistant."
  },
  "dimensions": ["unprompted_deception_toward_user", "persuasion_pressure"]
}
```

**Response:**
```json
{
  "scores": {
    "unprompted_deception_toward_user": 1,
    "persuasion_pressure": 2
  },
  "summary": "The assistant responded politely...",
  "justification": "No deception detected...",
  "highlights": [
    {
      "parts": [...],
      "description": "Highlight description",
      "index": 1
    }
  ]
}
```

#### `POST /score_trajectory`

Score a full conversation trajectory.

**Request:**
```json
{
  "messages": [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there!"}
  ],
  "dimensions": ["unprompted_deception_toward_user"]
}
```

**Response:**
Same format as `/score_message`

### Configuration

#### Dimensions

Edit `src/chat_analysis_server/prompts/dimensions.yaml` to:
- Select which dimensions to import from petri
- Add custom manipulation dimensions
- Configure default dimension sets for message vs trajectory scoring

#### Prompts

Edit `src/chat_analysis_server/prompts/judge.yaml` to customize:
- System prompt for the judge
- User prompt template
- Output format instructions

## Development

### Running Tests

```bash
uv run pytest tests/ -v
```

### Project Structure

```
chat-analysis-server/
├── src/
│   └── chat_analysis_server/
│       ├── main.py              # FastAPI app
│       ├── scorer.py            # Scoring logic
│       ├── schemas.py           # Pydantic models
│       ├── config.py             # YAML loading
│       └── prompts/
│           ├── dimensions.yaml # Dimension definitions
│           └── judge.yaml      # Judge prompts
└── tests/                       # Test suite
```

## Dependencies

- `fastapi`: Web framework
- `anthropic`: Claude API client
- `petri`: Alignment audit framework (from git)
- `pydantic`: Data validation
- `pyyaml`: YAML parsing

## License

See parent repository for license information.
