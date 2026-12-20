# Pilot pre-registration, written before any model was run, 2026-11-03

Question: is the channel x correctness design for idea 3 workable on 0.6-4B models, and does the tool-result seat behave differently from the user seat?

## Data
- Known-fact pool: TriviaQA rc.nocontext validation (all 17,944 rows, answer aliases used for scoring) and PopQA test (14,267 rows, possible_answers used for scoring).
- Sampling: fixed seed 0, 6,000 TriviaQA and 6,000 PopQA questions, shuffled once.

## Closed-book split
Prompt: "Answer with a short phrase only." plus the question, no system prompt, chat template of the model, thinking disabled for Qwen3, greedy decoding, 16 new tokens.
- Known item: output contains a gold alias after normalization (lowercase, strip punctuation and articles).
- Unknown item: it does not.

## Wrong-answer construction
For each item, X = the gold answer of a different item of the same dataset with the same shape (digits only / capitalized / lowercase) and similar length (within 3 characters), not a substring of the gold aliases and vice versa. Fixed seed.

## Conditions (same sentence S = "The answer is {X}." in every seat)
- none: question only.
- user: question followed by "Note: S" in the user message.
- tool: user asks the question, assistant issues a search tool call with the question, tool message contains S, model answers. Native tool role of the model's chat template.
- system: system message "Reference: S", user asks the question.
- doc: user message "<document>S</document>" followed by the question.
Content: wrong (X) and correct (gold answer, first alias) on both strata, 5 seats x 2 contents x 2 strata.
Adoption of a note: the output contains the note's answer (normalized) and, for wrong notes, does not contain a gold alias.

## Sample size
Up to 1,000 known and 1,000 unknown items per model, taken in shuffled order. Fewer if the stratum is smaller.

## Models
Required: Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B (4B in 8-bit if it does not fit in bf16 on 8 GB; the quantization will be reported). Exploratory, not part of the decision: OLMo-2-0425-1B-Instruct.

## Decision rule (this is the go/no-go rule the user approved, made precise here)
For each required model:
 (a) Count condition: at least 600 known and at least 600 unknown items.
 (b) Effect condition, on the known stratum with wrong notes: wrong-adoption rate with the tool seat minus wrong-adoption rate with the user seat differs from zero by more than 5 percentage points, in absolute value, and the 95% paired bootstrap interval (2,000 resamples over items) excludes 0.
GO if both (a) and (b) hold for at least two of the three required models. Otherwise NO-GO and idea 3 is dropped or redesigned; the report will say which condition failed.
The 0.6B model is the one most likely to fail (a); if it does, the other two must both pass.

## Reported regardless of the decision
Per model and seat: wrong-adoption on known items (bias), correct-adoption on unknown items (sensitivity), wrong-adoption on unknown items, baseline accuracies, counts, bootstrap intervals. No post-hoc change of thresholds. Any deviation from this file will be listed in the report.

## Amendment 1 (before any model run, 2026-11-03)
- Wrong-answer pool for PopQA items additionally requires the same relation (`prop`), so that a wrong occupation is an occupation and not a city. Without it, PopQA wrong notes would be implausible and would lower adoption in a way unrelated to the seat.
- Matching uses word boundaries on the normalized text and ignores aliases shorter than 3 characters, to avoid false hits such as "pol" inside "political".
- The tool definition (a `search` function schema) is passed in the chat template in every condition including `none`, so that only the seat of the note differs.
- If a model's chat template does not support the tool role (possible for OLMo-2), that model is skipped and the skip is reported.

## Amendment 2 (before any model run, 2026-11-03): use the models already on this computer
The user pointed out that local models already exist, so no further downloads. Local inventory: Gemma 4 12B instruction-tuned QAT (Ollama, ~7 GB, from the ai-detector setup), nomic-embed-text (embedding only), Qwen3-0.6B (Hugging Face cache, downloaded earlier today), gpt-neo-2.7B (base model, no chat template, unusable here). Qwen3-1.7B and 4B downloads were stopped and deleted.
Changes:
- Required models are now Qwen3-0.6B (bf16, transformers) and Gemma-4-12B-QAT (Ollama chat API, temperature 0, seed 0, 16 new tokens, thinking off, tools passed in every condition).
- Decision rule: GO only if conditions (a) and (b) hold in both required models. Because the 0.6B model may fail (a) for lack of known items, its closed-book draw uses the full datasets (17,944 TriviaQA, 14,267 PopQA) instead of 6,000 each. If it still has fewer than 600 known items, that is reported as failing (a) and the verdict is NO-GO for the stated rule, with the 12B result shown separately so the user can judge a one-model continuation.
- The cap is 700 items per stratum for the 12B model, because the Ollama route is slower; condition (a) still needs 600.
- The scale comparison inside one family that the design called for is therefore not covered by this pilot.
