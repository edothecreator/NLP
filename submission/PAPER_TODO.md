# Paper TODO (group)

Edit `submission/article_source.md` only; `article_draft.*` are generated. Each item is a
`**[STUDENT: ...]**` marker: write your text in its place and delete the marker.
`Select-String -Path submission\article_source.md -Pattern "STUDENT"` lists the ones left.
The article is 10 pages now; keep it at 12 pages or fewer.

| # | Where | What | Length |
| --- | --- | --- | --- |
| 1 | Title block, under the supervisor line | Confirm the spelling and order of both names | — |
| 2 | Section 2, first paragraph | Query string, databases, date run, records found / excluded (with reason) / kept, inclusion criteria | 3–5 sentences |
| 3 | Section 2, just before "Implications for Darija Sentiment Intelligence" | Resolve the working notes left in your text: Table 7 P/R/F of [3], Tables 7–8 headings of [22], majority polarity pp. 8–9 of [5], two Price summaries of [14] | Edit in place |
| 4 | Section 2, end of "Implications for Darija Sentiment Intelligence" | Align the implications with what the project implemented (no transliteration, dialect encoder, resampling or aspect scores) | 3–6 sentences |
| 5 | Section 4.6 "Comparison with the literature" | Compare Tables 3–8 with the Section 2 studies (corpus, labels, protocol first) and name the gap addressed | 1–2 paragraphs |
| 6 | "AI and Collaboration Statement", before References | Who did what, which AI tools were used for what, how their output was checked | 1 paragraph |

The comparative table (Table 1) and references 1–23 are generated from
`submission/literature_extraction.csv` (by `scripts/literature.py`). Change the grid, not the
article, and cite a grid row as `[n]` where n is its `article_id`. The project references follow
the grid automatically.

## Rebuild (article md/html/pdf and slides), from the project root

```powershell
$PY='.\.venv\Scripts\python.exe'; & $PY -X utf8 scripts\build_submission.py; & 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe' --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf="$PWD\submission\article_draft.pdf" "file:///$($PWD.Path -replace '\\','/')/submission/article_draft.html"; & $PY -X utf8 scripts\refresh_slides.py
```
