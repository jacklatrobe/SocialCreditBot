# Discord Social Credit Bot

An experimental Discord bot that intelligently tracks user behavior over time and responds thoughtfully to their sentiment, instead of replying to every message.

## 🎯 Project Purpose

This bot is designed as an experiment in **smart group chat moderation** that:
- **Tracks users over time** - Builds behavioral profiles from message history
- **Responds intelligently** - Only replies when actually needed, not to every message
- **Uses sentiment analysis** - Understands user needs through AI classification
- **Employs a dual scoring system**:
  - **Social Credit Score** (0-200): Measures overall user behavior and reputation
  - **Response Urgency Score** (0.0-1.0): Determines how urgently a user needs help

The bot observes conversations passively, building up understanding of each user's patterns, and only intervenes when its aggregation rules determine that action is warranted.

## 🏗️ Architecture

The bot follows **Clean Architecture** principles with an **Observer/Orchestrator pattern**:

```
┌─────────────────────────────────────────────────────────────┐
│                    Discord Platform                          │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
           ┌─────────────────┐
           │  Discord Client │  (Ingestion Layer)
           │   discord.py    │
           └────────┬────────┘
                    │ publishes SIGNAL_INGESTED
                    ▼
           ┌─────────────────┐
           │   Signal Bus    │  (Event Infrastructure)
           │  (Pub/Sub)      │
           └────┬────────┬───┘
                │        │
       ┌────────┘        └────────┐
       ▼                          ▼
┌──────────────┐          ┌──────────────┐
│ LLM Observer │          │ Orchestrator │
│              │          │              │
│ Classifies   │          │ Aggregates & │
│ Messages     │          │ Responds     │
└──────┬───────┘          └──────┬───────┘
       │                         │
       │ SIGNAL_CLASSIFIED       │ RESPONSE_GENERATED
       └────────┬────────────────┘
                ▼
         ┌─────────────┐
         │ User Profile │
         │  Aggregator  │
         │              │
         │ - Social     │
         │   Credit     │
         │ - Response   │
         │   Urgency    │
         └──────────────┘
```

### Components

1. **Ingestion Layer** (`app/ingest/`)
   - Discord client that receives messages
   - Publishes raw messages to signal bus

2. **LLM Observer** (`app/observer/`)
   - Subscribes to ingested messages
   - Classifies messages using LLM (purpose, sentiment, urgency, toxicity)
   - Publishes classified messages

3. **User Profile Aggregator** (`app/orchestrator/aggregator.py`)
   - **Core innovation of this system**
   - Tracks user behavior over time
   - Maintains two key scores:
     - **Social Credit Score**: Long-term behavior reputation
     - **Response Urgency Score**: Short-term need for assistance
   - Determines when to trigger the ReAct agent

4. **ReAct Orchestrator** (`app/orchestrator/`)
   - Receives aggregated signals that warrant action
   - Uses LangGraph ReAct agent for intelligent responses
   - Only invoked when aggregation rules are triggered

5. **Infrastructure** (`app/infra/`)
   - Signal bus for event-driven communication
   - Database for persistence (SQLite)
   - Task manager for background processes

## 🎮 How It Works

### The Dual Scoring System

#### Social Credit Score (0-200, starts at 100)
Tracks **long-term user reputation** and behavior quality:

**Increases (+1 to +3 per message) for:**
- Asking questions (+3)
- Non-toxic chat (+2)
- Friendly greetings (+1)
- Consecutive good behavior (bonus)
- Receiving helpful responses (+2)

**Decreases (-5 to -15 per message) for:**
- Severe toxicity (-15)
- Moderate toxicity (-8)
- Spam (-10)
- Consecutive bad behavior (additional penalty)

**Effects:**
- Users with low social credit (<70) are flagged as "problematic"
- Low social credit users have lower thresholds for toxic intervention
- High social credit users get slight response priority

#### Response Urgency Score (0.0-1.0, starts at 0.0)
Tracks **immediate need for response**:

**Rapid increases (questions trigger fast):**
- Questions from new users: +0.9 (1-2 messages to trigger)
- Questions from regular users: +0.7
- High urgency classification: +0.8

**Moderate increases (watch and wait):**
- Complaints: +0.4
- High toxicity: +0.4 (slower build-up)

**Natural decay:**
- Decreases by 5% per message if no urgent actions
- Resets to 75% of current value after bot responds

### Message Flow Example

```
User sends: "Hey, how do I install this?"
     │
     ▼
[Discord Client] receives message
     │
     ▼
[LLM Observer] classifies:
     - Purpose: "question"
     - Urgency: "medium"
     - Toxicity: "none"
     - Sentiment: "neutral"
     │
     ▼
[Aggregator] processes:
     - Is this a new user? YES (5 messages total)
     - Response urgency: 0.0 → 0.9 (+0.9 for new user question)
     - Social credit: 100 → 103 (+3 for question)
     - Threshold check: 0.9 ≥ 0.6 (new user question threshold)
     │
     ▼
[TRIGGER: NEW_USER_QUESTION] 🚨
     │
     ▼
[ReAct Agent] invoked:
     - Analyzes conversation context
     - Generates helpful response
     - Posts to Discord channel
     │
     ▼
[Aggregator] records response sent:
     - Response urgency: 0.9 → 0.675 (75% reduction)
     - Social credit: 103 → 105 (+2 for receiving help)
     - Sets 3-minute cooldown
```

### When Does the Bot Respond?

The bot uses **response urgency thresholds** to decide when to reply:

| Trigger Type | Threshold | Build Speed | Example |
|--------------|-----------|-------------|---------|
| **New User Questions** | 0.6 | FAST (1-2 msgs) | First-time user asks "How do I...?" |
| **Regular Questions** | 0.7 | FAST (1-2 msgs) | Experienced user asks question |
| **Complaints** | 0.5 | MEDIUM (2-3 msgs) | User expresses frustration |
| **Toxic Escalation** | 0.8 (0.6 for low credit) | SLOW (watch & wait) | Repeated toxic behavior |
| **High Urgency** | 0.9 | IMMEDIATE | Critical classification |
| **Repeat Issues** | 0.7 (monitored users) | MEDIUM | Problematic users needing attention |

**Cooldown System:**
- 3-minute cooldown after responding to a user
- Prevents spam and over-engagement
- Gives users time to self-solve

## 🚀 Setup & Installation

### Prerequisites

- Python 3.11 or higher
- Discord Bot Token (from [Discord Developer Portal](https://discord.com/developers/applications))
- OpenAI API Key (for LLM classification)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/jacklatrobe/SocialCreditBot.git
cd SocialCreditBot
```

2. **Install dependencies**
```bash
pip install -e .
```

3. **Configure environment**
```bash
cp .env.example .env
# Edit .env with your credentials
```

4. **Set up Discord Bot**
   - Create a new application at [Discord Developer Portal](https://discord.com/developers/applications)
   - Create a bot and copy the token
   - Enable "Message Content Intent" in Bot settings
   - Generate invite URL with permissions: Send Messages, Read Message History
   - Invite bot to your server

5. **Configure `.env` file**
```env
# Required
DISCORD_BOT_TOKEN=your_discord_bot_token_here
LLM_API_KEY=your_openai_api_key_here

# Optional - defaults shown
LLM_MODEL=gpt-4o-mini
DB_PATH=./data/app.db
ADMIN_API_HOST=127.0.0.1
ADMIN_API_PORT=8000
```

### Running the Bot

**Standard Mode:**
```bash
python main.py
```

**Docker Mode:**
```bash
docker build -t socialcreditbot .
docker run -d --env-file .env -p 8000:8000 socialcreditbot
```

The bot will:
- Start the Discord client
- Start the FastAPI admin server on port 8000
- Begin observing and classifying messages
- Respond when aggregation rules trigger

## 📊 Monitoring & API

The bot includes a FastAPI admin server for monitoring and testing.

### Health Check Endpoints

**Full Health Check:**
```bash
curl http://localhost:8000/health
```

**Simple Health (for load balancers):**
```bash
curl http://localhost:8000/health/simple
```

### User Profile Endpoints

**View All Profiles:**
```bash
curl http://localhost:8000/profiles
```

**View Specific User:**
```bash
curl http://localhost:8000/profiles/{user_id}
```

**Aggregator Statistics:**
```bash
curl http://localhost:8000/profiles/stats
```

### Testing Endpoint

**Simulate a Message:**
```bash
curl -X POST http://localhost:8000/simulate_message \
  -H "Content-Type: application/json" \
  -d '{
    "content": "How do I install this?",
    "user_id": "12345",
    "username": "test_user"
  }'
```

### API Documentation

Interactive API docs available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 🔧 Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DISCORD_BOT_TOKEN` | *required* | Discord bot token from developer portal |
| `LLM_API_KEY` | *required* | OpenAI API key |
| `LLM_MODEL` | `gpt-4o-mini` | OpenAI model to use for classification |
| `LLM_TEMPERATURE` | `1.0` | LLM temperature for response generation |
| `DB_PATH` | `./data/app.db` | SQLite database path |
| `ADMIN_API_HOST` | `127.0.0.1` | Admin API host |
| `ADMIN_API_PORT` | `8000` | Admin API port |
| `MAX_MESSAGES_PER_MINUTE` | `100` | Rate limit for message processing |
| `MAX_LLM_CALLS_PER_MINUTE` | `50` | Rate limit for LLM API calls |
| `TRAINING_DATA_ENABLED` | `true` | Enable training data collection |
| `TRAINING_DATA_PATH` | `./data/training_data.jsonl` | Training data storage path |

### Aggregator Configuration

The aggregator is configured in `app/orchestrator/aggregator.py`:

```python
UserProfileAggregator(
    profile_retention_days=30,      # How long to keep user profiles
    response_cooldown_minutes=3,    # Cooldown between responses
    max_profiles_in_memory=1000     # Memory cache size
)
```

### Response Thresholds

Thresholds can be adjusted in `_evaluate_trigger_conditions()`:

```python
# Questions: Fast response threshold
question_threshold = 0.6 if profile.is_new_user else 0.7

# Complaints: Medium response threshold
complaint_threshold = 0.5

# Toxic behavior: Higher threshold (watch and wait)
toxic_threshold = 0.8  # or 0.6 for low social credit users
```

## 📈 User Profile Data

Each user profile tracks:

### Basic Stats
- Total messages sent
- First seen / last seen timestamps
- User activity patterns

### Behavior Scores
- **Social Credit Score** (0-200): Overall reputation
- **Response Urgency Score** (0.0-1.0): Immediate need for help
- Consecutive good/bad message streaks

### Classification Aggregates
- Message purpose counts (questions, complaints, social, etc.)
- Urgency level distribution
- Toxicity level distribution  
- Sentiment analysis trends

### Response Tracking
- Last response received timestamp
- Cooldown expiration
- Unanswered questions count
- Unresolved complaints count

### Behavioral Flags
- `is_new_user`: First 5 messages
- `is_frequent_questioner`: >10 questions
- `is_problematic_user`: Low social credit or toxic behavior
- `requires_monitoring`: Needs attention (high urgency or complaints)

## 🧪 Development

### Project Structure

```
SocialCreditBot/
├── app/
│   ├── config.py                    # Configuration management
│   ├── ingest/                      # Discord message ingestion
│   │   ├── discord_client.py
│   │   └── message_processor.py
│   ├── observer/                    # LLM classification observer
│   │   └── llm_observer.py
│   ├── llm/                         # LLM integration
│   │   ├── client.py                # OpenAI client
│   │   ├── classification.py        # Message classification
│   │   └── training_data.py         # Training data collection
│   ├── orchestrator/                # Response orchestration
│   │   ├── aggregator.py            # ⭐ User profile aggregator
│   │   ├── react_orchestrator.py   # ReAct agent orchestrator
│   │   ├── react_agent.py           # LangGraph ReAct agent
│   │   ├── react_state.py           # Agent state management
│   │   ├── react_context.py         # Agent context
│   │   └── tools/                   # ReAct agent tools
│   ├── signals/                     # Signal definitions
│   │   ├── base.py
│   │   └── discord.py
│   ├── infra/                       # Infrastructure
│   │   ├── bus.py                   # Event bus (pub/sub)
│   │   ├── db.py                    # Database (SQLite)
│   │   ├── models.py                # Database models
│   │   └── task_manager.py          # Background task management
│   └── monitoring/                  # Health checks
│       └── health.py
├── main.py                          # Application entry point
├── Dockerfile                       # Container configuration
├── pyproject.toml                   # Python project config
└── README.md                        # This file
```

### Key Files to Understand

1. **`app/orchestrator/aggregator.py`** - The heart of the system
   - User profile tracking
   - Social credit scoring
   - Response urgency scoring
   - Trigger evaluation logic

2. **`app/observer/llm_observer.py`** - Message classification
   - LLM-based message analysis
   - Event-driven signal processing

3. **`app/orchestrator/react_orchestrator.py`** - Response generation
   - ReAct agent integration
   - Priority queue management
   - Response delivery

4. **`main.py`** - Application lifecycle
   - FastAPI server setup
   - Discord bot lifecycle
   - Component initialization

### Testing

The bot includes pytest configuration:

```bash
# Install test dependencies
pip install -e .[dev]

# Run tests
pytest

# Run with coverage
pytest --cov=app
```

### Code Quality

```bash
# Format code
black app/

# Sort imports
isort app/

# Lint
flake8 app/

# Type checking
mypy app/
```

## 🎓 Design Philosophy

### Why Not Respond to Every Message?

Traditional Discord bots respond to **every command or mention**, creating noise and interrupting natural conversation flow. This bot takes a different approach:

1. **Observe First**: Build understanding of user patterns over time
2. **Aggregate Signals**: Multiple messages build urgency scores
3. **Respond Strategically**: Only when aggregated data warrants action
4. **Consider Context**: New users vs. regulars, toxic patterns, complaint escalation

### The Social Credit Experiment

The social credit system is **not punitive** - it's a reputation score that helps the bot understand:
- Who asks good questions (higher credit)
- Who contributes positively (higher credit)
- Who exhibits problematic behavior (lower credit, faster intervention)

### Response Urgency vs. Social Credit

These two scores serve **different purposes**:

- **Social Credit**: Long-term reputation, slow to change, influences thresholds
- **Response Urgency**: Short-term need, fast to change, triggers responses

Example: A user with **high social credit** (200) but **high urgency** (0.8) from unanswered questions → Bot responds to help a good community member.

Example: A user with **low social credit** (40) and **moderate toxicity** urgency (0.6) → Bot intervenes early to prevent escalation.

## 📝 License

See LICENSE file for details.

## 🤝 Contributing

This is an experimental project. Contributions, ideas, and feedback are welcome!

## 🔗 Links

- **Repository**: https://github.com/jacklatrobe/SocialCreditBot
- **Discord Developer Portal**: https://discord.com/developers/applications
- **LangGraph Documentation**: https://langchain-ai.github.io/langgraph/
- **OpenAI API**: https://platform.openai.com/

---

**Note**: This bot is designed as an experiment in intelligent group chat moderation. The social credit and response urgency systems are designed to create thoughtful, context-aware bot behavior rather than spam-like responses to every message.
