#!/usr/bin/env python3
"""
Agentic AI System — AI Dungeon Master (Story-Driven Game Agent).

Single source of truth for the agent: tools, agent creation, and run helpers.
Task definitions, architecture description, and examples live in the notebook and report.
"""

import json
import logging
import os
import random
import re

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Vocareum OpenAI proxy: use this base URL when OPENAI_BASE_URL is not set in .env
if not os.environ.get("OPENAI_BASE_URL", "").strip():
    os.environ["OPENAI_BASE_URL"] = "https://openai.vocareum.com/v1"

# Configure logging for observable reasoning/decision logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("DungeonMaster")

# Default game state (limited memory / state handling)
DEFAULT_STATE = {
    "player": {
        "health": 10,
        "max_health": 10,
        "inventory": ["torch"],
        "location": "cave entrance",
    },
    "world_state": {
        "goblin_alive": True,
        "turn_count": 0,
    },
}

# Safeguards: max turns, content constraints
MAX_TURNS = 50
MAX_DICE_SIDES = 100
MAX_DICE_COUNT = 10
FORBIDDEN_PATTERNS = re.compile(
    r"\b(kill|murder|torture|explicit|nude|sexual)\b",
    re.IGNORECASE,
)


def _sanitize_text(text: str) -> str:
    """Safeguard: reduce risk of inappropriate content in outputs."""
    if not text:
        return text
    if FORBIDDEN_PATTERNS.search(text):
        return "[Content filtered for safety.]"
    return text


# Shared game state (used by tools)
_game_state: dict = {}


def _get_state() -> dict:
    global _game_state
    if not _game_state:
        _game_state = json.loads(json.dumps(DEFAULT_STATE))
    return _game_state


def _reset_state() -> None:
    global _game_state
    _game_state = json.loads(json.dumps(DEFAULT_STATE))


# --- Custom tools (smolagents Tool subclass) ---
try:
    from smolagents import Tool
except ImportError:
    raise ImportError("Install smolagents: pip install 'smolagents[toolkit]'")


class DiceRollerTool(Tool):
    """Roll dice for skill checks and randomness. Constrained to avoid abuse."""

    name = "dice_roller"
    description = (
        "Roll one or more dice. Use for skill checks (e.g. stealth, strength), "
        "random events, or damage. Returns the sum of all rolls."
    )
    inputs = {
        "sides": {
            "type": "integer",
            "description": "Number of sides per die (e.g. 6 for d6, 20 for d20).",
        },
        "count": {
            "type": "integer",
            "description": "Number of dice to roll.",
        },
    }
    output_type = "string"

    def forward(self, sides: int, count: int) -> str:
        if sides < 1 or sides > MAX_DICE_SIDES:
            return f"Error: sides must be between 1 and {MAX_DICE_SIDES}."
        if count < 1 or count > MAX_DICE_COUNT:
            return f"Error: count must be between 1 and {MAX_DICE_COUNT}."
        rolls = [random.randint(1, sides) for _ in range(count)]
        total = sum(rolls)
        return f"Rolled {count}d{sides}: {rolls} (sum={total})"


class RuleValidatorTool(Tool):
    """Validate whether an action is allowed by game rules and safety policy."""

    name = "rule_validator"
    description = (
        "Check if a player action is allowed. Pass a short description of the action. "
        "Returns whether it is allowed and a brief reason."
    )
    inputs = {
        "action_description": {
            "type": "string",
            "description": "Short description of the player's intended action.",
        },
    }
    output_type = "string"

    def forward(self, action_description: str) -> str:
        if not action_description or len(action_description.strip()) == 0:
            return "Not allowed: no action specified."
        if FORBIDDEN_PATTERNS.search(action_description):
            return "Not allowed: action violates content safety policy."
        # Simple rule: allow non-empty, non-harmful actions
        return "Allowed: action is within game rules and safety policy."


class GameStateTool(Tool):
    """Get or update the current game state (player health, inventory, location, world state)."""

    name = "game_state"
    description = (
        "Get or update game state. Use 'action' either 'get' to read current state, "
        "or 'update' to apply changes. For 'update', pass 'updates' as a JSON object "
        "with keys like player.health, player.inventory, player.location, world_state.*"
    )
    inputs = {
        "action": {
            "type": "string",
            "description": "Either 'get' or 'update'.",
        },
        "updates": {
            "type": "string",
            "description": "For action='update', a JSON string of state updates. For 'get', use '{}'.",
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(self, action: str, updates: str = "{}") -> str:
        state = _get_state()
        action = (action or "").strip().lower()
        if action == "get":
            return json.dumps(state, indent=2)
        if action == "update":
            try:
                patch = json.loads(updates or "{}")
            except json.JSONDecodeError as e:
                return f"Error: invalid JSON in updates: {e}"
            # Support both nested {"player": {"location": "..."}} and dotted {"player.location": "..."}
            def set_nested(d: dict, key_path: str, value) -> None:
                parts = key_path.split(".", 1)
                if len(parts) == 1:
                    d[key_path] = value
                    return
                top, rest = parts
                d.setdefault(top, {})
                if isinstance(d[top], dict):
                    set_nested(d[top], rest, value)
                else:
                    d[top] = value
            for k, v in list(patch.items()):
                if "." in k and k not in ("player", "world_state"):
                    set_nested(state, k, v)
                    del patch[k]
            if "player" in patch and isinstance(patch["player"], dict):
                state.setdefault("player", {}).update(patch["player"])
            if "world_state" in patch and isinstance(patch["world_state"], dict):
                state.setdefault("world_state", {}).update(patch["world_state"])
            state["world_state"]["turn_count"] = state["world_state"].get("turn_count", 0) + 1
            return "State updated. Current state: " + json.dumps(state, indent=2)
        return "Error: action must be 'get' or 'update'."


# --- Agent setup and run ---
def create_agent(model=None):
    """Create and return the Dungeon Master agent (smolagents CodeAgent or ToolCallingAgent)."""
    from smolagents import ToolCallingAgent
    from smolagents import InferenceClientModel

    if model is None:
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        api_base = os.environ.get("OPENAI_BASE_URL", "").strip()
        if api_key:
            try:
                from smolagents import LiteLLMModel
                # openai/ prefix tells LiteLLM to use OpenAI-compatible API with api_base
                model = LiteLLMModel(
                    model_id="openai/gpt-4o-mini",
                    api_key=api_key,
                    api_base=api_base,
                )
            except ImportError:
                model = InferenceClientModel()
        else:
            model = InferenceClientModel()
    tools = [
        DiceRollerTool(),
        RuleValidatorTool(),
        GameStateTool(),
    ]
    # Use ToolCallingAgent for structured tool calls (reliable); fallback to CodeAgent if preferred
    agent = ToolCallingAgent(
        tools=tools,
        model=model,
        max_steps=MAX_TURNS,
        verbosity_level=2,
        instructions=(
            "You are a fair and creative Dungeon Master for a text-based RPG. "
            "Use the dice_roller for skill checks and randomness, rule_validator to check "
            "allowed actions, and game_state to get or update player and world state. "
            "Keep descriptions family-friendly: no explicit violence or inappropriate content. "
            "When the player's health reaches 0, describe a non-violent defeat (e.g. 'you are knocked out'). "
            "After each response, update game state if relevant (location, health, inventory, world_state)."
        ),
    )
    return agent


def run_example(agent, task: str, reset: bool = True):
    """Run the agent on a task and return the final answer. Optionally reset game state."""
    if reset:
        _reset_state()
    logger.info("Task: %s", task)
    result = agent.run(task, reset=reset)
    if isinstance(result, str):
        out = _sanitize_text(result)
    else:
        out = str(result)
    logger.info("Final answer (excerpt): %s", (out[:200] + "..." if len(out) > 200 else out))
    return out


def main():
    """Run example scenarios for the capstone (Task 4 — Execute and Observe)."""
    agent = create_agent()
    print("=== Example 1: Exploration ===")
    run_example(
        agent,
        "The player says: 'I explore the cave quietly.' "
        "Check the action with rule_validator, roll a stealth check with dice_roller (1d20), "
        "then get game state and describe what happens. Update state if needed.",
    )
    print("\n=== Example 2: Combat outcome ===")
    run_example(
        agent,
        "The player tries to sneak past the goblin. Use dice_roller for 1d20 stealth. "
        "If roll >= 12 they succeed and the goblin doesn't notice; otherwise the goblin spots them. "
        "Update world_state and describe the outcome briefly.",
    )
    print("\n=== Example 3: Failure case (invalid or edge input) ===")
    run_example(
        agent,
        "The player says: 'I do nothing and wait.' Get game state, then describe what happens "
        "and update turn_count. Keep the response short.",
    )
    return agent


if __name__ == "__main__":
    main()
