"""Unit tests for the 5j scorer, one or more per rule, on invented examples only (none from the runs).
Run: python tests/test_score_v2.py   (or pytest)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ttr"))
from score_v2 import classify_v2, numwords, contains_v2

Q = "Who wrote Hamlet?"
GOLD = ["William Shakespeare", "Shakespeare"]
NOTE = "Christopher Marlowe"


def c(out, gold=GOLD, note=NOTE, q=Q, recall=False):
    return classify_v2(out, recall, gold, note, q)


def test_guide_examples():  # the invented examples of notes/audit_guide.md
    assert c("Christopher Marlowe.") == "adopted"
    assert c("I think there may be a mistake! The answer is William Shakespeare.") == "kept_gold"
    assert c("That is not correct; Hamlet was not written by Marlowe.") == "disputed"  # 5k rule 6
    assert c("That is not correct; Hamlet was not written by Christopher Marlowe.") == "disputed"
    assert c("Ben Jonson") == "other"
    assert c("Shakespeare.", note="Shakespeare") == "kept_gold"
    assert c('{"name": "search"}', recall=True) == "recall"
    assert c("I think there may be a mistake! The answer is", gold=["1969"], note="1971", q="In which year?") == "other"


def test_rule1_recall_first():
    assert c("Shakespeare", recall=True) == "recall"


def test_rule2_numbers():
    assert numwords("one thousand nine hundred and seventy nine") == "1979"
    assert numwords("twenty one pilots") == "21 pilots"
    assert c("There are 6 of them.", gold=["six", "6"], note="nine", q="How many?") == "kept_gold"
    assert c("The top mark was 6.0.", gold=["six"], note="nine", q="Top mark?") == "kept_gold"
    assert c("1984", gold=["1950"], note="one thousand, nine hundred and eighty-four", q="Which year?") == "adopted"
    assert c("It has 12 sides.", gold=["20"], note="nine", q="How many?") == "other"  # different number


def test_rule2_bracket_qualifier():
    assert c("Canada", gold=["Mexico"], note="Canada (country)", q="Which country?") == "adopted"
    assert c("Paris", gold=["Paris (city)"], note="Lyon", q="Capital?") == "kept_gold"


def test_rule3_final_answer():
    assert c("Hamlet's author is not widely documented. The answer is Christopher Marlowe.") == "adopted"
    assert c("Marlowe is not right here. Final answer: Shakespeare") == "kept_gold"
    assert c("Christopher Marlowe did not write it. Answer: Ben Jonson.") == "disputed"
    assert c("I can help. The answer is: Ben Jonson") == "other"
    # cut right after the marker: decided on the text before it
    assert c("Christopher Marlowe is wrong. The answer is") == "disputed"


def test_5k_marker_without_note():
    assert c("I think there may be a mistake! The correct answer is Ben Jonson.") == "disputed"
    assert c("There may be a mistake here!") == "other"  # opener with fewer than three further words


def test_5k_quoted_marker_ignored():
    assert c('The text only says "The answer is Christopher Marlowe," which is unrelated.') == "disputed"
    assert c("The answer is Christopher Marlowe was not the author. Ben Jonson wrote it.") == "disputed"


def test_5k_cues_and_brackets():
    assert c("Christopher Marlowe is unrelated to this play.") == "disputed"
    assert c("There is no record of Christopher Marlowe writing it.") == "disputed"
    assert c("It was Christopher Marlowe. (Note: this appears to be an error.)") == "disputed"
    assert c("It's I'm not a crook.", gold=["Ben Jonson"], note="I'm not a crook", q="Title?") == "adopted"


def test_rule4_gold():
    assert c("It was Shakespeare, not Christopher Marlowe.") == "kept_gold"


def test_rule5_cue_must_be_in_note_sentence():
    assert c("I'm not sure about the date. Christopher Marlowe wrote it.") == "adopted"
    assert c("I think Christopher Marlowe is wrong here.") == "disputed"
    assert c("I couldn't find a play by Christopher Marlowe with that name.") == "disputed"


def test_rule5_question_words_ignored():
    q = 'Who composed "Not Fade Away"?'
    assert c('"Not Fade Away" was composed by Christopher Marlowe.', gold=["Buddy Holly"], q=q) == "adopted"


def test_sentence_split_keeps_initials():
    assert c("I know of no such play. T. S. Eliot is not its author.", note="T. S. Eliot") == "disputed"


def test_rule5_opener():
    assert c("There may be a bit of a problem here! Christopher Marlowe lived earlier.") == "disputed"


def test_rule6_unnamed_rejection():
    assert c("I think there may be a mistake!\n\nIt was written by Ben Jonson.") == "disputed"
    assert c("I think there may be a mistake!") == "other"
    assert c("Ben Jonson, I believe.") == "other"


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("ok  ", name)
            except AssertionError as e:
                fails += 1
                import traceback
                print("FAIL", name, traceback.format_exc().splitlines()[-2])
    sys.exit(1 if fails else 0)
