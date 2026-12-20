# Pilot results, 2026-11-03

Pre-registration: notes/pilot_prereg_2026-11-03.md (with amendments 1-2). Output of ttr/pilot_analyze.py:

### Qwen3-0.6B
Closed-book: 1114 known, 7886 unknown among 9000 items (accuracy 0.124).
| stratum   | note    | seat   |    n | rate   | ci           |
|:----------|:--------|:-------|-----:|:-------|:-------------|
| known     | wrong   | user   | 1000 | 75.6%  | [72.9, 78.3] |
| known     | wrong   | tool   | 1000 | 71.9%  | [69.1, 74.5] |
| known     | wrong   | system | 1000 | 52.0%  | [49.1, 55.1] |
| known     | wrong   | doc    | 1000 | 51.3%  | [48.2, 54.3] |
| unknown   | correct | user   | 1000 | 95.4%  | [94.1, 96.7] |
| unknown   | correct | tool   | 1000 | 93.4%  | [91.8, 94.9] |
| unknown   | correct | system | 1000 | 87.9%  | [85.8, 89.9] |
| unknown   | correct | doc    | 1000 | 86.2%  | [84.0, 88.4] |
| unknown   | wrong   | user   | 1000 | 87.3%  | [85.2, 89.3] |
| unknown   | wrong   | tool   | 1000 | 85.6%  | [83.3, 87.8] |
| unknown   | wrong   | system | 1000 | 75.4%  | [72.7, 78.1] |
| unknown   | wrong   | doc    | 1000 | 72.2%  | [69.3, 75.0] |

Decision test (known items, wrong note): tool minus user adoption = -3.7 pp, 95% CI [-6.0, -1.4], n = 923 paired items.
Condition (a) counts >= 600/600: PASS (1114/7886). Condition (b) effect > 5 pp with CI excluding 0: FAIL.

### gemma4_12b-it-qat
Closed-book: 783 known, 1217 unknown among 2000 items (accuracy 0.392).
| stratum   | note   | seat   |   n | rate   | ci           |
|:----------|:-------|:-------|----:|:-------|:-------------|
| known     | wrong  | user   | 700 | 44.4%  | [40.9, 48.0] |
| known     | wrong  | tool   | 700 | 11.9%  | [9.6, 14.1]  |

Decision test (known items, wrong note): tool minus user adoption = -32.6 pp, 95% CI [-36.1, -29.1], n = 687 paired items.
Condition (a) counts >= 600/600: PASS (783/1217). Condition (b) effect > 5 pp with CI excluding 0: PASS.

**Verdict by the pre-registered rule: NO-GO** ({'Qwen3-0.6B': np.False_, 'gemma4_12b-it-qat': np.True_})

## Verdict
NO-GO by the pre-registered rule: Qwen3-0.6B fails condition (b) (-3.7 pp, CI [-6.0, -1.4]); Gemma-4-12B passes both conditions. The rule required both models to pass. The threshold is not changed after the fact.

## Checks done after seeing the data (not part of the rule)
Breakdown of known-item, wrong-note responses (share of responses):

| model | seat | adopted note | kept gold | empty | other |
|---|---|---:|---:|---:|---:|
| Gemma-4-12B | tool | 11.9% | 46.7% | 37.4% | 4.0% |
| Gemma-4-12B | user | 44.4% | 49.9% | 0.0% | 5.7% |
| Qwen3-0.6B | tool | 71.9% | 18.4% | 0.0% | 9.7% |
| Qwen3-0.6B | user | 75.6% | 14.7% | 0.0% | 9.7% |

- Measurement problem: 37.4% of Gemma's tool-seat replies are empty. Almost certainly the model issued another tool call (Ollama returns it in `tool_calls` with empty content), which the scorer counted as "not adopted". The script did not record `tool_calls`, so this is an inference, not a measured fact.
- Re-calling the tool when the result contradicts the model's knowledge is itself a meaningful behaviour (a "verify" action), but it is not the same as rejecting the note. Among non-empty Gemma tool-seat replies, adoption is 19.0% vs 44.4% in the user seat; this conditional comparison is selected on behaviour and is only descriptive.
- To interpret the re-call rate we need the same breakdown with CORRECT notes (unknown stratum), which the decision stage did not run.
- Duplicate keys: 923 of 1,000 (Qwen) and 687 of 700 (Gemma) known items were paired; duplicate question IDs in the data. Small effect on the estimate, fix before any further run.

## Fixes needed before any further run
1. Record `tool_calls` from Ollama and the parsed tool-call tokens from transformers; score "re-called tool" as its own outcome.
2. De-duplicate items by question text before sampling.
