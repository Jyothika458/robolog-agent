# Application screenshots

Captured on 2026-12-16 from the running Gradio app (`app.py`), launched from cell 11 of
`notebooks/RoboLog_Evaluation_Colab.ipynb` with Qwen2.5-Coder-7B-Instruct (4-bit) on a Colab T4.
They are unedited browser captures of real runs. Every answer shown was re-computed locally on the
official data afterwards.

| File | What it shows | Verified |
|---|---|---|
| `01_home.png` | Home page: the question box, the Pandas/SQL agent choice and example questions | - |
| `02_pandas_semantic.png` | Semantic question ("HPC outlet static pressure (Ps30)") answered by the Pandas agent: the generated code maps Ps30 to `s_11`, plus the result table and the RAG sources | 48.1798 matches the local computation. **Note:** the natural-language sentence gives the unit as "bar"; C-MAPSS gives Ps30 in psia. The number is right but the unit was invented by the model. |
| `03_sql_failed_repair.png` | **Genuine failure.** The SQL agent on "Which joint has the highest mean motor temperature?" fails after 3 attempts (pandas-style `idxmax()` inside SQL, `CatalogException`). Self-repair ran but did not recover the query | Matches the evaluation finding that SQL struggles with multi-column questions |
| `04_pandas_same_question.png` | The same question with the Pandas agent: correct in 1 attempt (`j6_temp`) | j6_temp matches the local computation |
| `05_plot.png` | Plot request: the generated matplotlib code, the figure (j2 torque in episode 5, coloured by task phase), summary statistics and RAG sources | mean 20.9188 matches the local computation |
| `06_detection.png` | Anomaly explainer tab: residual z-score detector at quantile 0.99, 18 detected events | 18 events, the same as `results/detection.csv` |
| `07_explain.png` | Explanation of event E002 (episode 2, joint j4): likely cause **bearing wear** (correct; injected fault F02), plus the evidence list, recommended action, signal plot and the JSON evidence given to the LLM | Ground truth F02 = bearing_wear, steps 64–173 |

The app ran behind a temporary `gradio.live` share link, which is not part of the deliverable. For
anyone other than the author, run it locally (`python app.py`); the code-execution guard is not a
security sandbox.
