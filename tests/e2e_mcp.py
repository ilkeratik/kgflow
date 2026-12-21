"""End-to-end test of the 5-tool MCP stdio server against the demo project (requires Neo4j + ingested demo)."""

import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = sys.argv[1]


async def main() -> None:
    params = StdioServerParameters(
        command=os.path.join(os.path.dirname(sys.executable), "kgflow-mcp"),
        env={**os.environ, "KGFLOW_PROJECT_ROOT": ROOT},
    )
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            init = await s.initialize()
            tools = await s.list_tools()
            info = getattr(init, "server_info", None) or getattr(init, "serverInfo", None)
            print("server:", info.name, "| instructions:", bool(init.instructions))
            print("tools:", [t.name for t in tools.tools])

            ctx = await s.call_tool(
                "kg_context",
                {"task": "where is tax applied in the order total?", "token_budget": 900, "bookmark_key": "e2e-demo"},
            )
            text = ctx.content[0].text
            print("kg_context head:", text.splitlines()[0])

            sym = json.loads((await s.call_tool("kg_query", {"query": "compute_total", "mode": "symbol"})).content[0].text)
            m = sym["matches"][0]
            print("kg_query(symbol):", m["symbol"]["qualified_name"], "called_by=", m["called_by"], "docs=", len(m["documented_in"]))

            imp = json.loads((await s.call_tool("kg_query", {"query": "round_money", "mode": "impact"})).content[0].text)
            print("kg_query(impact) round_money dependents:", [d["qname"] for d in imp["dependents"]])

            ver = json.loads((await s.call_tool("kg_verify", {"text": "Call `compute_totals(items)` in src/shop/billing.py"})).content[0].text)
            print("kg_verify bad -> passed:", ver["passed"], "issues:", [i["category"] for i in ver["issues"]])

            ref = "sym:" + m["symbol"]["id"].split("sym:", 1)[1]
            les = json.loads((await s.call_tool("kg_learn", {
                "action": "record",
                "task_summary": "student discount",
                "insight": "New discount policies must subclass `DiscountPolicy` and be selected in `OrderService.checkout`; tax is applied after discount inside `compute_total`.",
                "evidence_refs": [ref, "sym:does-not-exist"],
                "anti_pattern": "Applying discounts after tax or outside compute_total",
            })).content[0].text)
            print("kg_learn(record):", les)
            bad = json.loads((await s.call_tool("kg_learn", {"action": "record", "task_summary": "x", "insight": "made up", "evidence_refs": ["nope"]})).content[0].text)
            print("ungrounded lesson rejected:", not bad["accepted"])
            prop = json.loads((await s.call_tool("kg_learn", {"action": "propose", "lesson_id": les["lesson_id"]})).content[0].text)
            print("kg_learn(propose):", prop["proposal_id"], prop["target"], prop["action"], "Δtok", prop["token_delta"])
            print(prop["diff"][:900])


asyncio.run(main())
