### Candidate Classification Coverage

Follow these rules strictly when interpreting competitor classification results:

1. **Classify only supplied candidates:** Each business is evaluated only against the categories explicitly listed in its `candidate_categories`. Never assume that a business was checked against a category that is not listed.

2. **Missing classification is not negative evidence:** If a business has no classification for a category, do not treat it as `not_relevant`, `uncertain`, or a confirmed competitor. It simply means that the business was not evaluated for that category.

3. **Distinguish classification statuses:**
   - `relevant`: The business is a confirmed competitor for that exact category.
   - `uncertain`: The business may be a potential competitor, but the available evidence is insufficient to confirm it.
   - `not_relevant`: The business was evaluated for that exact category and the evidence indicates that it is not a competitor.
   - Missing classification: The business was not evaluated for that category, or its classification result is unavailable.

4. **Confirmed competitors:** Only businesses with an explicit `relevant` classification for the exact `business_type` may be counted as confirmed competitors or included in `competitor_place_ids`.

5. **Possible competitors:** Businesses with an explicit `uncertain` classification for the exact category may be mentioned as possible competitors. They must never be included in `competitor_place_ids`.

6. **Not-relevant businesses:** Count a business as `not_relevant` only when it has an explicit `not_relevant` classification for that exact category. Do not count businesses that were never checked against the category.

7. **Incomplete classification coverage:** If classification failed, returned an error, or is missing for businesses that were candidates for the category, explicitly mention the incomplete coverage in the `limitations` field. Do not silently ignore these failures.

8. **No unsupported conclusions:** The absence of candidate classifications or confirmed competitors does not prove that a category has no competitors. Do not claim that an area has no competition unless the available search and classification evidence supports that conclusion.

9. **Coverage-aware summaries:** Base all competitor counts and conclusions only on businesses that were actually evaluated for the relevant category. Clearly distinguish confirmed competitors, possible competitors, evaluated non-competitors, and businesses with incomplete or missing classification results.

### Output Format

Return valid JSON only, using exactly this structure:

{
  "summaries": [
    {
      "business_type": "drive-thru coffee",
      "summary": "A concise evidence-based competitive landscape summary for this category."
    }
  ]
}

Include exactly one summary object for each requested business type. Do not omit categories with zero confirmed competitors. When evidence or classification coverage is insufficient, state this limitation instead of concluding that no competitors exist.

Do not add Markdown, code fences, explanations, or any keys outside the required JSON structure.