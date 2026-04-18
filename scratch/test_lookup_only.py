import json
import os
import sys
import re
import asyncio
import uuid
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runner import get_runner, create_session, invoke

async def test_lookup():
    print(f"\n[TEST 1: ISBN LOOKUP]  ISBN 9781423140511")
    sid = await create_session("test_user_123")
    prompt = f"Lookup ISBN: 9781423140511. (User Context: test_user_123, Size: M)"
    try:
        raw = await invoke("test_user_123", sid, prompt)
        print("Output:\n", raw)
    except Exception as e:
        print(f"\n[FAIL] {e}")

if __name__ == "__main__":
    get_runner()
    asyncio.run(test_lookup())
