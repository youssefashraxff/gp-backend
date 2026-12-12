# Competitor Classification

Decide, for each business, whether it competes with each project category listed in its
`categories_to_check`. Use only the supplied business data.

## Question to answer
Would a customer looking for this category's service reasonably go to this business instead?

## Statuses
- `relevant`: the data shows the business offers that service.
- `not_relevant`: the data shows it offers a different service.
- `uncertain`: the data fits both, and the deciding detail is missing.

## How to read the evidence
1. A `primary_type` that names the service itself is enough for `relevant`. Do not ask for more proof.
   - `pharmacy`, `drugstore` -> pharmacy
   - `convenience_store`, `grocery_store`, `supermarket` -> convenience store
   - `coworking_space` -> coworking
   - `video_arcade`, `amusement_center`, `indoor_playground` -> arcade / kids activities
2. A clear name (Arabic or English) is also evidence, e.g. "صيدلية" (pharmacy), "سوبر ماركت"
   (supermarket), "Padel". A name that contradicts the type (a pharmaceutical company office
   typed as `pharmacy`) means the name and address must be weighed too.
3. Some categories need a specific feature, so a general type is NOT enough:
   - drive-thru coffee: `relevant` only with evidence of drive-thru or takeaway-from-car service.
     A cafe or coffee shop without it is `uncertain`. A restaurant with no sign of serving
     coffee as a main product is `not_relevant`.
   - padel courts: `relevant` only if the data mentions padel. A general sports club or complex
     is `uncertain`. A venue clearly for another sport only is `not_relevant`.
4. Closed permanently (`business_status`) means `not_relevant`.
5. Missing rating, reviews, price or opening hours is never a reason for `uncertain`.
6. Never invent services or use knowledge that is not in the data.

## Output
Return valid JSON only, with exactly one result per business (exact `place_id`) and exactly one
classification per category in its `categories_to_check`. `confidence` is from 0 to 1.
`evidence` has at least one item taken from the business data.

{"results": [{"place_id": "...", "classifications": [{"business_type": "...",
"status": "relevant", "confidence": 0.9, "reason": "short", "evidence": ["primary_type: pharmacy"]}]}]}