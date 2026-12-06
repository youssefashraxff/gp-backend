import asyncio, json
from app.phases.research.agents.site.site_analysis import build_site_graph

site = {"name": "Manara / M Hub, New Obour City", "lat": 30.32376, "lng": 31.5566816}

async def main():
    r = await build_site_graph().ainvoke({"site": site})
    with open("site_output.json", "w", encoding="utf-8") as f:
        json.dump(r, f, indent=2, ensure_ascii=False, default=str)
    print("saved site_output.json")

asyncio.run(main())