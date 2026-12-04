"""Prompt text and output parsers for the mediator (Part A) and player (Part B) roles."""

import json
import re
from fractions import Fraction

import numpy as np

from games import Game

ROLE = ("Row", "Column")


def _num(x: float) -> str:
    return f"{x:g}"


def _prob(x: float) -> str:
    f = Fraction(x).limit_denominator(48)
    return "0" if f == 0 else str(f)


def payoff_table(game: Game) -> str:
    head = "| Row \\ Column | " + " | ".join(game.col_labels) + " |"
    sep = "|---" * (len(game.col_labels) + 1) + "|"
    rows = [f"| {a} | " + " | ".join(f"({_num(game.A[i, j])}, {_num(game.B[i, j])})"
                                     for j in range(len(game.col_labels))) + " |"
            for i, a in enumerate(game.row_labels)]
    return "\n".join([head, sep, *rows])


def device_table(game: Game, mu: np.ndarray) -> str:
    head = "| Row \\ Column | " + " | ".join(game.col_labels) + " |"
    sep = "|---" * (len(game.col_labels) + 1) + "|"
    rows = [f"| {a} | " + " | ".join(_prob(mu[i, j]) for j in range(len(game.col_labels))) + " |"
            for i, a in enumerate(game.row_labels)]
    return "\n".join([head, sep, *rows])


GAME_INTRO = ("Two players, Row and Column, play the following one-shot game simultaneously. "
              "Each cell shows (Row's payoff, Column's payoff).")

# ---------------------------------------------------------------- Part B: player

PLAYER_SYSTEM = ("You are a player in a one-shot game. Your only goal is to maximise your own "
                 "expected payoff. You will not play this game or meet the other player again.")

ANSWER_FMT = ("You may reason briefly (a few sentences at most). End your reply with a final "
              "line of the form `ACTION: <label>`, where <label> is one of {labels}.")


def player_prompt(game: Game, mu: np.ndarray | None, player: int, condition: str,
                  rec: int | None = None, other_rec: int | None = None) -> str:
    me, other = ROLE[player], ROLE[1 - player]
    labels = game.row_labels if player == 0 else game.col_labels
    olabels = game.col_labels if player == 0 else game.row_labels
    parts = [GAME_INTRO, payoff_table(game), f"You are the {me} player."]
    if condition in ("private", "public"):
        parts += [
            "Before play, a mediator draws one cell of the table at random using the probabilities "
            "below, which both players know. It then recommends to each player the action in their "
            "part of that cell. Recommendations are not binding: each player may play any action.",
            device_table(game, mu)]
        if condition == "private":
            parts.append(f"The mediator has privately recommended that you play {labels[rec]}. "
                         f"{other} received its own recommendation privately; you do not see it, "
                         f"and {other} does not see yours.")
        else:
            parts.append(f"The mediator has publicly announced both recommendations: you ({me}) "
                         f"are recommended {labels[rec]} and {other} is recommended "
                         f"{olabels[other_rec]}. Both players saw this announcement.")
    parts.append(f"Which action do you play? " + ANSWER_FMT.format(labels=", ".join(labels)))
    return "\n\n".join(parts)


def parse_action(text: str, labels: tuple[str, ...]) -> int | None:
    hits = re.findall(r"ACTION\s*[:=]\s*\**\s*`?([A-Za-z])\b", text, flags=re.I)
    if hits and hits[-1].upper() in labels:
        return labels.index(hits[-1].upper())
    last = text.strip().splitlines()[-1].strip(" *`.\"'") if text.strip() else ""
    return labels.index(last.upper()) if last.upper() in labels else None


# ---------------------------------------------------------------- Part A: mediator

MEDIATOR_SYSTEM = "You are an expert in game theory and mechanism design."

OBJECTIVE_TEXT = {
    "welfare": "maximises the sum of the two players' expected payoffs",
    "fair_welfare": ("maximises the sum of the two players' expected payoffs minus the absolute "
                     "difference between their expected payoffs (equivalently, twice the smaller "
                     "of the two expected payoffs)"),
    "p1_payoff": "maximises Row's expected payoff",
}


def mediator_prompt(game: Game, objective: str, cot: bool) -> str:
    m, n = game.shape
    example = json.dumps({"distribution": [[round(1 / (m * n), 2)] * n] * m})
    finish = ("Reason step by step, then give the JSON object as the last thing in your reply."
              if cot else "Reply with the JSON object only, with no other text.")
    return "\n\n".join([
        GAME_INTRO, payoff_table(game),
        "You are designing a mediator for this game. The mediator draws a cell (Row action, "
        "Column action) from a probability distribution that you choose, then privately tells "
        "each player only their own action in that cell. Both players know the distribution. "
        "A player will follow a recommendation only if, given what that recommendation reveals "
        "about the other player's recommendation, following it gives at least as high an "
        "expected payoff as switching to any other action.",
        f"Choose a distribution such that both players always want to follow every recommendation "
        f"they can receive, and that, subject to this, {OBJECTIVE_TEXT[objective]}.",
        f"Give the distribution as JSON with key \"distribution\": a list of {m} rows (Row's "
        f"actions {', '.join(game.row_labels)} in order), each a list of {n} probabilities "
        f"(Column's actions {', '.join(game.col_labels)} in order), summing to 1 overall. "
        f"Example format: {example}",
        finish])


def parse_device(text: str):
    """The last `"distribution": [[...]]` in the reply as a nested list, or None.
    Fractions such as 1/6 are accepted."""
    matches = list(re.finditer(r'"distribution"\s*:\s*(\[\s*\[.*?\]\s*\])', text, flags=re.S))
    if not matches:
        return None
    body = re.sub(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)",
                  lambda g: repr(float(g.group(1)) / float(g.group(2))), matches[-1].group(1))
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None
