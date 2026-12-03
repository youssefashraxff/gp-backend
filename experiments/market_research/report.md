# Market research variants, ranked

| # | variant | runs | setup failures | sites | gates | tool_calls | invalid_tool_calls | agent_turns | questions | groups_covered | sources_relevant_citable | relevant_citable_per_question | wasted_questions | facts | number_grounded | facts_fresh_source | escalations | support_rate | expected_recall | cost_usd | llm_seconds | stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `A[tools|gemini/gemini-4-hydrogen|agent_v1|limit6] B[-]` | 2 | 4 | 1 | 2/2 | 6.00 | 0.00 | 5.50 ±1.50 | 6.00 | 6.00 | 25.00 ±1.00 | 4.17 ±0.17 | 1.50 ±0.50 |  |  |  |  |  |  | 0.04 ±0.01 | 55.84 ±10.90 |
| 2 | `A[tools|groq/openai/gpt-oss-120b|agent_v1|limit6] B[-]` | 16 | 8 | 2 | 16/16 | 5.94 ±0.24 | 0.00 | 6.94 ±0.24 | 5.94 ±0.24 | 5.44 ±0.61 | 37.38 ±13.48 | 6.33 ±2.34 | 0.69 ±0.68 |  |  |  |  |  |  | 0.00 ±0.00 | 24.12 ±21.34 |
| 3 | `A[tools|groq/openai/gpt-oss-120b|agent_v1|limit4] B[-]` | 4 | 2 | 2 | 4/4 | 4.00 | 0.00 | 5.00 | 4.00 | 3.75 ±0.43 | 21.75 ±11.97 | 5.44 ±2.99 | 0.50 ±0.50 |  |  |  |  |  |  | 0.00 ±0.00 | 5.34 ±0.26 |
| 4 | `A[tools|gemini/gemini-3.1-flash-lite|agent_v1|limit4] B[-]` | 6 | 0 | 2 | 6/6 | 3.33 ±0.75 | 0.00 | 4.33 ±0.75 | 3.33 ±0.75 | 3.33 ±0.75 | 17.67 ±8.50 | 5.51 ±2.93 | 0.50 ±0.50 |  |  |  |  |  |  | 0.00 ±0.00 | 44.85 ±32.09 |
| 5 | `A[tools|gemini/gemini-3.1-flash-lite|agent_v1|limit6] B[-]` | 12 | 0 | 2 | 12/12 | 3.25 ±0.43 | 0.00 | 4.25 ±0.43 | 3.25 ±0.43 | 3.25 ±0.43 | 24.42 ±7.27 | 7.62 ±2.50 | 0.50 ±0.65 |  |  |  |  |  |  | 0.00 ±0.00 | 38.38 ±39.91 |
| 6 | `A[tools|gemini/gemini-3.1-flash-lite|agent_v1|limit8] B[-]` | 6 | 0 | 2 | 6/6 | 2.83 ±0.69 | 0.00 | 3.83 ±0.69 | 2.83 ±0.69 | 2.83 ±0.69 | 26.83 ±11.72 | 9.29 ±3.23 | 0.00 |  |  |  |  |  |  | 0.00 ±0.00 | 16.18 ±20.89 |
| 7 | `A[frozen] B[gemini/gemini-4-hydrogen@low|synthesis_v1]` | 3 | 3 | 1 | 3/3 |  |  |  | 6.00 | 6.00 | 22.00 | 3.67 | 1.00 | 13.33 ±1.89 | 0.81 ±0.10 | 0.58 ±0.01 | 2.67 ±0.94 | 0.92 |  | 0.03 ±0.00 | 22.86 ±4.23 |
| 8 | `A[frozen] B[gemini/gemini-3.1-flash-lite|synthesis_v1]` | 18 | 0 | 2 | 18/18 |  |  |  | 4.83 ±1.67 | 4.17 ±1.34 | 32.67 ±15.04 | 7.03 ±2.83 | 0.33 ±0.47 | 5.28 ±0.56 | 0.76 ±0.17 | 0.57 ±0.16 | 1.00 | 0.88 ±0.13 |  | 0.00 ±0.00 | 19.64 ±47.06 |
| 9 | `A[frozen] B[gemini/gemini-3.8-flash|synthesis_v1]` | 2 | 4 | 1 | 2/2 |  |  |  | 3.00 | 3.00 | 35.00 | 11.67 | 0.00 | 12.50 ±0.50 | 0.64 ±0.09 | 0.52 ±0.02 | 3.00 |  |  |  | 141.50 ±15.68 |
| ✗ | `A[tools|groq/openai/gpt-oss-20b|agent_v1|limit6] B[-]` | 6 | 0 | 2 | 4/6 | 6.00 | 0.00 | 7.00 | 4.00 ±2.83 | 3.83 ±2.73 | 33.83 ±25.07 | 8.46 ±1.53 | 0.33 ±0.47 |  |  |  |  |  |  | 0.00 ±0.00 | 8.99 ±8.55 |
| ✗ | `A[tools|gemini/gemini-3.8-flash|agent_v1|limit6] B[-]` | 0 | 6 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| ✗ | `A[tools|groq/openai/gpt-oss-120b|agent_v1|limit8] B[-]` | 0 | 6 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| ✗ | `A[frozen] B[gemini/gemini-4-hydrogen|synthesis_v1]` | 6 | 6 | 2 | 0/6 |  |  |  | 6.00 | 4.50 ±0.50 | 38.50 ±13.50 | 6.42 ±2.25 | 0.50 ±0.50 | 0.00 |  |  | 0.00 |  |  | 0.02 ±0.00 | 45.03 ±15.82 |
| ✗ | `A[frozen] B[gemini/gemini-3.8-flash@low|synthesis_v1]` | 0 | 6 | 0 | 0/0 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

✗ = failed a gate in at least one run, or no run completed (unranked). Setup failures (network drops, timeouts, rate limits, quotas) are left out of the runs and the ranking.
