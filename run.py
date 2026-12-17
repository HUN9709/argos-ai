"""Standalone and in-process entry point for the offline evaluation demo."""
import json
import sys

if __package__:
    from .replay import sample_replay
else:
    from replay import sample_replay


def demo() -> dict:
    result = sample_replay()
    picks = result["picks"]
    summary = (f"공통 {len(result['pool'])}종목 · 가격 기준 {', '.join(picks['price'])}"
               f" · 모의 LLM {', '.join(picks['llm'])}")
    return {"summary": summary, "result": result}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(demo(), ensure_ascii=False, indent=2, allow_nan=False))
