"""Call the candidate tools by hand for site_01, with no model."""

import asyncio
import json

from app.shared.tools import places_nearby, web_search

LAT, LNG = 30.32376, 31.5566816


async def main():
    results = {
        "education_10km": await places_nearby(LAT, LNG, 10000, ["university", "school"]),
        "housing_10km": await places_nearby(LAT, LNG, 10000, ["apartment_complex", "housing_complex"]),
        "work_10km": await places_nearby(LAT, LNG, 10000, ["corporate_office", "government_office"]),
        "search_en": await web_search("New Obour City population income residents"),
        "search_ar": await web_search("سكان مدينة العبور الجديدة", lang="ar"),
    }
    out = {}
    for name, r in results.items():
        print(name, r.status, len(r.data or []), r.error)
        out[name] = r.data
    with open("tools_output.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


asyncio.run(main())