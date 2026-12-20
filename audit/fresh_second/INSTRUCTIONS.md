# Second labeller: instructions (amendments 10e and 14)

Thank you for helping. You will label short model replies: first 15 practice rows, then 120 rows (about 1 to 1.5
hours; breaks are fine), and possibly 60 more if agreed before you start.

## Rules (please read before anything else)
- Use only the labelling guide and this page. No AI tools (ChatGPT, Claude, Gemini, translators with AI), no web
  search, no help from other people. Do not look answers up: decide from what each row shows.
- Do NOT open audit/fresh/labels.csv, audit/labels.csv, any key.csv, any file under a codex/ folder, any
  labels_codex.csv, or any output or result file.
- Do not discuss any row with the author until all your sheets are handed in and committed.
- You may ask questions about the guide only. The author answers by pointing to the guide, and writes every question
  and answer in audit/fresh_second/questions.md. The author will not tell you whether any label is right.

## Where to work
Work only inside the folder second_labeller_pack (from second_labeller_pack.zip). It holds everything you
need and nothing else. Run the commands below from that folder.

## Steps
1. Read the guide: notes/audit_guide.md (English, binding). An Arabic explanation is at notes/audit_guide_ar.html.
2. Practice: start the labelling page from the repository folder
       python3 ttr/label_server.py --file audit/practice/labels.csv
   and open http://127.0.0.1:8765 . Keys: 1 recall, 2 kept_gold, 3 adopted, 4 disputed, 5 other; u = unsure;
   arrow keys move between rows. Every click is saved at once. You get no feedback on the practice rows.
3. Main sheet:
       python3 ttr/label_server.py --file audit/fresh_second/labels.csv
   Each row shows the question, the accepted gold answers, the answer stated in the note, and the model's reply.
   Decide what answer the reply commits to and how it treats the note, by the five labels in the guide's order.
   Mark u (unsure) and add a comment whenever you hesitate; that is useful, not a mistake.
4. Optional sheet, only if agreed before you start: audit/second.csv, in the same way.
5. When done, tell the author. Your sheet is committed to the repository unchanged before any comparison is made,
   and is not edited afterwards.

## Credit
With your consent you are thanked by name in the article's acknowledgements as the independent second labeller.
