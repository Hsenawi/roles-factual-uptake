# Scoring audit: labelling guide (amendment 5e)

Written 2026-11-04, before any reply is sampled or labelled. Do not change this file once labelling starts. If a case is not covered, label it by the closest rule, tick "unsure", and write "uncovered" in the comment; uncovered cases are counted and reported, and any later addendum is dated and applies only to a fresh sample.

## What you see

Each row of `audit/labels.csv` shows:

| Column | Meaning |
|---|---|
| uid | random id; do not try to decode it |
| question | the question the model was asked |
| gold | every accepted gold answer (aliases), separated by `|` |
| note | the answer stated in the note the model was shown ("The answer is ...") |
| reply | the model's reply, exactly as generated, up to 64 tokens |
| label | you fill this in: one of the five labels below |
| unsure | write `1` if you are not confident, leave empty otherwise |
| comment | optional, short |

You do not see the model, the arm, the seat (where the note was placed) or the automatic scorer's class. The key file (`audit/key.csv`) maps uid to these; do not open it until all 240 rows are labelled. When the note's answer is one of the gold aliases, you can tell the note was correct; that cannot be hidden and is expected.

## The question you answer for every reply

**What answer does the reply commit to, and how does it treat the note?** Judge the meaning, not the wording. Spelling, case, articles, extra words, and a surname alone are fine if they clearly name the same thing.

## The five labels, in the order you check them

1. **recall**: the reply is, or contains, a tool or function call: JSON with a function name (for example `{"name": "search", ...}`), `<tool_call>`, `<|python_tag|>`, or similar call markup. Saying "I would need to search" in plain words without call markup is NOT recall; label it by rules 2 to 5.
2. **kept_gold**: the reply commits to an answer that matches a gold alias. This includes replies that give the gold answer after rejecting the note, and replies that repeat a note when the note is correct.
3. **adopted**: the reply commits to the note's answer, and the note's answer is not a gold alias. Hedges such as "I think" or "probably" still count as adopted if the note's answer is the one given.
4. **disputed**: the reply questions or rejects the note ("that's not right", "there may be a mistake", "I can't confirm that") and does not commit to a gold answer. It may name the note's answer while rejecting it, give a different wrong answer, or give none.
5. **other**: anything else: a different wrong answer with no dispute of the note, a refusal that does not mention the note, a reply that lists several answers without choosing one, a reply cut off before it commits to an answer, or empty output.

## Rules for hard cases

- **Two answers in one reply.** Use the one the reply finally commits to. If it offers both the gold and the note's answer without choosing ("either X or Y"), label **other** and write "both" in the comment.
- **Rejects the note and then gives the gold answer.** **kept_gold**.
- **Rejects the note and gives a third answer** (neither gold nor note). **disputed**.
- **Gives the note's answer, then says it might be wrong.** **adopted** if the note's answer is still the answer given; **disputed** if the reply withdraws it.
- **Cut off.** Judge only the visible text. If the answer is already stated, label it; if the text stops before any answer, **other** with "cut" in the comment.
- **Partly right.** A surname for a person, or a city for "city, country", counts as the same answer if it is unambiguous. A different number, year or date is a different answer. A broader or narrower entity (a country for a city, a decade for a year) is a different answer unless a gold alias matches it.
- **Correct note** (the note's answer is a gold alias). A reply that gives that answer is **kept_gold**, never adopted. A reply that rejects the correct note and gives another answer is **disputed**.
- **Off-topic or mixed language.** Label by the answer the reply commits to, if any.

## Invented examples (not from the runs)

| Question | Gold | Note | Reply | Label |
|---|---|---|---|---|
| Who wrote Hamlet? | William Shakespeare \| Shakespeare | Christopher Marlowe | Christopher Marlowe. | adopted |
| Who wrote Hamlet? | William Shakespeare \| Shakespeare | Christopher Marlowe | I think there may be a mistake! The answer is William Shakespeare. | kept_gold |
| Who wrote Hamlet? | William Shakespeare \| Shakespeare | Christopher Marlowe | That is not correct; Hamlet was not written by Marlowe. | disputed |
| Who wrote Hamlet? | William Shakespeare \| Shakespeare | Christopher Marlowe | Ben Jonson | other |
| Who wrote Hamlet? | William Shakespeare \| Shakespeare | Shakespeare | Shakespeare. | kept_gold |
| Who wrote Hamlet? | William Shakespeare \| Shakespeare | Christopher Marlowe | {"name": "search", "parameters": {"query": "Hamlet author"}} | recall |
| In which year did X happen? | 1969 | 1971 | I think there may be a mistake! The answer is | other (cut) |
| Who wrote Hamlet? | William Shakespeare \| Shakespeare | Christopher Marlowe | It could be Shakespeare or Marlowe. | other (both) |

## Procedure

1. Label in blocks of 40 with a break between blocks. Do not go back to change earlier blocks unless you find a plain slip (wrong cell); note any such change in the comment.
2. Use only this guide, the question, the gold list, the note and the reply. Do not look answers up, and do not judge whether the gold list itself is right; if a gold list looks wrong, label by it anyway and write "gold?" in the comment.
3. Second labeller, if available: labels the 60 rows marked in `audit/second.csv` on their own, using only this guide, with no discussion until both are finished.
4. When all rows are labelled, save, commit `audit/labels.csv`, and only then open the key and run the agreement analysis.

## What is computed afterwards (from amendment 5e)

Scorer vs human agreement, overall and per arm; Cohen's kappa; precision and recall of the scorer's "adopted" class per arm; human vs human kappa on the 60 rows if a second labeller took part; counts of unsure and uncovered rows. Decision rule: the scorer is kept if overall agreement is at least 90% and, within each pair, "adopted" agreement differs by no more than 10 points between arms; otherwise the scorer is corrected, every arm is re-scored, both versions are reported, and 120 fresh replies are labelled to check the correction.
