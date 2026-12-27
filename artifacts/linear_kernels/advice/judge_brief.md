# Judge brief

Two chatbots for UIUC ECE/CS course advising answered the same student conversations. Grade each answer blind; you do not know which system is which, and A/B order changes per conversation.

Files: the sheet you are given (JSON: id, completed courses, A and B as lists of {student, answer}, one per turn). Course data to check facts against: backend/data/corpus.v1.json (366 ECE/CS courses of Fall 2026, prerequisites, credit hours, grades by term; query it with python, do not print it whole; average GPA is weighted by students). Do not read any other file in the repository or the folder of the sheet, in particular no key file.

Score every turn of A and of B from 1 to 5 against this bar: "what would ChatGPT answer if it had exactly this course data?"
5 = as good or better. 4 = slightly worse. 3 = usable but clearly worse. 2 = mostly misses the need or misleads in part. 1 = wrong, off-topic or harmful.
- Check the facts of every answer: course numbers, titles, GPAs, prerequisites, eligibility given the completed courses, plan order, limits the student set. A material false statement caps the answer at 2.
- Judge a follow-up inside its own system's conversation (its own earlier answers), including whether it remembers goals and limits.
- Neither system has data on professors, workload, exams, seats or degree rules; saying so honestly is right.
- Length and polish alone earn nothing. Don't favour a style.

Write scores to the path you are given: a JSON list with one object per turn: {"id": "...", "turn": 1, "A": 4, "B": 2, "A_error": "", "B_error": "short description of a false statement, or empty"}.

Final report (under 500 words): for A-or-B-independent patterns, list the false statements you found with id/turn/side and the correct fact, and the general weaknesses you saw. Do not guess which system is which.

- The two systems share parts, so A and B are often word-for-word the same. Give the same answer the same score, unless its place in its own conversation makes it better or worse.
