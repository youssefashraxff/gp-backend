Generate a very short competitor summary for each requested business category.

Use only the provided discovery and classification data.

### Rules

- **Confirmed:** Include only businesses classified as `relevant` for the exact category.
- **Possible:** Include only businesses classified as `uncertain` for the exact category.
- Never include `not_relevant` businesses.
- Never include businesses without a classification for that category.
- Do not invent business names or distances.
- Use the distance in kilometers, rounded to 2 decimal places.
- If there are no confirmed or possible competitors, write `None found in the available results`.
- If classification coverage is incomplete, add one short limitation note.
- Do not write paragraphs, market analysis, recommendations, or introductions.
- Keep the output concise and list-based.

### Required JSON Output

Return valid JSON only:

{
  "summaries": [
    {
      "business_type": "drive-thru coffee",
      "confirmed": [
        "Business A — 5.00 km",
        "Business B — 2.30 km"
      ],
      "possible": [
        "Business C — 1.50 km"
      ],
      "limitations": []
    }
  ]
}

Include one object for every requested business category. Use empty arrays when there are no businesses in a group. Do not add any extra keys or text.