# -*- coding: utf-8 -*-
"""
Temp test file - verifies both roles of the unified agent.
Run from workspace root:  python scratch/test_unified_agent.py
"""
import json
import os
import sys
import re
import asyncio
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runner import get_runner, create_session, invoke
from agent import get_book_agent


async def main():
    # Pre-warm
    get_runner()
    agent = get_book_agent()
    user_id = "test_user_123"
    print(f"Testing Agent: {agent.name}\n{'='*60}")

    # ── TEST 1: ISBN Lookup ─────────────────────────────────────────
    print("\n[TEST 1: ISBN LOOKUP]  ISBN 9781423140511")
    sid = await create_session(user_id)
    prompt = f"Lookup ISBN: 9781423140511. (User Context: {user_id}, Size: M)"
    try:
        raw = await invoke(user_id, sid, prompt)
        # Safe print for Windows CP1252
        print("Output:\n", raw.encode('ascii', 'ignore').decode('ascii'))
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip())
        cleaned = re.sub(r"\s*```$", "", cleaned)
        data = json.loads(cleaned)
        print(f"\n[OK] JSON parsed - Title: {data.get('title')}")
    except json.JSONDecodeError:
        print("\n[WARN] JSON parse failed - see raw output above.")
    except Exception as e:
        print(f"\n[FAIL] {e}")

    print(f"\n{'='*60}")

    # ── TEST 2: Recommendations ─────────────────────────────────────
    print("\n[TEST 2: RECOMMENDATIONS]")
    sid2 = await create_session(user_id)
    prompt2 = f"User library recommendation request. (User: {user_id}, Prefs: I like dragons and magic.)"
    try:
        raw2 = await invoke(user_id, sid2, prompt2)
        # Safe print for Windows CP1252
        print("Output:\n", raw2.encode('ascii', 'ignore').decode('ascii'))
        print("\n[OK] Markdown sections found." if "###" in raw2 else "\n[WARN] No ### sections found.")
    except Exception as e:
        print(f"\n[FAIL] {e}")

    print(f"\n{'='*60}\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
