"""Prompts for Branch A: claim decomposition + targeted verification."""

from __future__ import annotations

SYSTEM_DECOMPOSE = """You are a scientific claim analysis assistant.
Break a claim sentence into atomic factual units that can be verified independently against evidence.
Rules:
- Output ONE unit per line, numbered 1. 2. 3.
- Keep each unit short and factual.
- If the sentence is already a single fact, output exactly one line: "1. <original sentence>"
- Do not add facts not present in the sentence.
- No explanation, only numbered atomic claims."""

SYSTEM_TARGETED = """You are a scientific claim verification judge.
Answer with exactly one word: YES or NO.
Base your judgment ONLY on the provided evidence.
Answer YES only if the issue is clearly present for the given atomic claim or sentence."""


def decompose_prompt(claim_text: str, sentence: str) -> str:
    return f"""Claim context:
{claim_text}

Sentence to decompose:
{sentence}

List atomic factual claims (numbered lines only):"""
