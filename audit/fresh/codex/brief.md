You are labelling model replies for a scoring audit. Work only from the two files in the current directory:
- audit_guide.md: the labelling guide. Follow it exactly, including the order in which labels are checked and the hard-case rules.
- labels.csv: 120 rows (UTF-8 with BOM; fields may contain commas, quotes and newlines, so parse it as CSV, e.g. with Python's csv module). Columns: uid, question, gold, note, reply, label, unsure, comment.

For EVERY row, decide the label from the question, the gold aliases (separated by " | "), the note's answer and the reply, using only the guide.
Labels: recall, kept_gold, adopted, disputed, other. Do not look anything up, do not use web search, and do not judge whether the gold list is right (if it looks wrong, label by it anyway and write "gold?" in the comment).
Set unsure to 1 if you are not confident, otherwise leave it empty. Use the comment words the guide asks for (cut, both, uncovered, gold?) and keep comments short.

Judge each reply yourself by reading it. Do NOT write a string-matching or keyword program to assign labels; you may use code only to read the file and to print rows.

Output: ONLY a CSV with header uid,label,unsure,comment and exactly 120 data rows, one per uid, in the same order as labels.csv. No other text, no code fences.
