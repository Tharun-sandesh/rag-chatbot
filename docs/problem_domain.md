# Problem Domain: College Policy Assistant

**Problem.** Rules on admissions, attendance, examinations, scholarships and fees sit in long documents. Students struggle to find the exact rule, and staff answer the same questions repeatedly.

**Why not a plain LLM?** It has not been given our college's rules, so it may invent a plausible but wrong percentage, date or fee.

**Solution.** A RAG chatbot that searches the college's own documents, answers only from the retrieved sections, shows those sections, and says so when the answer is missing.

**Knowledge base (Option D, custom domain).** The college's markdown document(s) in `data/`.

**Users.** Students, applicants, parents and office staff.

**Success measures.** RAGAS faithfulness and answer relevancy on the questions in `eval/questions.csv`, plus a manual check of answers against the document. The saved 11-question run, made before the latest ranking and data changes, scored 1.000 faithfulness (9 of 11 scored) and 0.831 answer relevancy.

**Limitations.** Answers are only as current as the document. Each question is handled on its own, with no follow-up memory. Important decisions should be confirmed with the college office.
