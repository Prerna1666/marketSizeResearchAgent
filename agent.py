from dotenv import load_dotenv
load_dotenv()

from groq import Groq
import json, os, requests, re

client = Groq()
MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
# MODEL = "llama3-groq-70b-8192-tool-use-preview"

findings = {}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search Google for market data, reports, statistics",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Fetch and read the full text of a URL",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a math expression. e.g. '5_000_000_000 * 1.08 ** 5'",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_finding",
            "description": "Save a key fact to memory. key = short label, value = the data",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {"type": "string"}
                },
                "required": ["key", "value"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_all_findings",
            "description": "Return everything saved so far. Use before writing final report.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
]

def search_web(query: str) -> str:
    try:
        r = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": os.environ["SERPER_API_KEY"]},
            json={"q": query, "num": 5},
            timeout=10
        )
        results = r.json().get("organic", [])
        if not results:
            return "No results found."
        return "\n\n".join(
            f"Title: {x.get('title')}\nURL: {x.get('link')}\nSnippet: {x.get('snippet')}"
            for x in results
        )
    except Exception as e:
        return f"Search failed: {e}"

def fetch_page(url: str) -> str:
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        text = re.sub(r"<[^>]+>", " ", r.text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:3000]
    except Exception as e:
        return f"Fetch failed: {e}"

def calculate(expression: str) -> str:
    try:
        safe = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow}
        result = eval(expression, {"__builtins__": safe})
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"

def save_finding(key: str, value: str) -> str:
    findings[key] = value
    return f"Saved: {key}"

def get_all_findings() -> str:
    if not findings:
        return "No findings saved yet."
    return "\n".join(f"- {k}: {v}" for k, v in findings.items())

TOOL_MAP = {
    "search_web": search_web,
    "fetch_page": fetch_page,
    "calculate": calculate,
    "save_finding": save_finding,
    "get_all_findings": get_all_findings,
}

SYSTEM_PROMPT = """
You are a market research analyst. When given a product and market:
1. Search for current market size data (use multiple queries)
2. Fetch the most promising URLs to get real numbers
3. Save each key finding with save_finding
4. Calculate projections (5-year forecast at stated CAGR)
5. Call get_all_findings, then write a structured report

Always cite your sources. If data conflicts, note both figures.
"""

def run_agent(task: str):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": task}
    ]

    for i in range(15):
        response = client.chat.completions.create(
            model=MODEL,
            tools=TOOLS,
            messages=messages
        )

        choice = response.choices[0]
        finish_reason = choice.finish_reason
        print(f"\n[step {i+1}] {finish_reason}")

        if finish_reason == "stop":
            print("\n── FINAL REPORT ──")
            print(choice.message.content)
            return

        if finish_reason == "tool_calls":
            messages.append(choice.message)

            for tool_call in choice.message.tool_calls:
                name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)
                print(f"  → {name}({args})")

                result = TOOL_MAP[name](**args)
                print(f"  ← {str(result)[:80]}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result)
                })

if __name__ == "__main__":
    run_agent("What is the market size of electric toothbrushes in India? Include CAGR and 5-year forecast.")