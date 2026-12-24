# RetainRight Project Board

Kanban with four planned sprints. The work finished ahead of the plan. Completion dates come from Git tags.

| Sprint | Planned dates | Module | Actual | Tag | Result against the exit criterion |
|---|---|---|---|---|---|
| 1 | Nov 30 - Dec 11 | M2 | Dec 9 | `v0.2.0-module2` | Met |
| 2 | Dec 14 - Dec 25 | M3 | Dec 11 | `v0.3.0-module3` | Met |
| 3 | Dec 28 - Jan 8 | M4 | Dec 16, tuned Dec 21 | `v0.4.0-module4`, `v0.5.0-module5-tuning` | Delivered; AUC, lift and fairness targets **missed** |
| 4 | Jan 11 - Jan 22 | M5-Final | Dec 21 and Dec 24 | `v0.6.0-module5`, `v1.0.0-final` | Delivered; pre-deployment ethics gate **open** |

| Ticket | Title | Sprint | Status |
|---|---|---|---|
| RR-01 | Init repo, DVC, CI | 1 | Done |
| RR-02 | RCA fishbone and 5 Whys | 1 | Done |
| RR-03 | Architecture and data dictionary | 1 | Done |
| RR-04 | Technical RAID log | 1 | Done |
| RR-05 | Ethics Gate 1 sign-off | 2 | Open: no committee exists for a simulated client |
| RR-06 | Kaggle ingest and data checks | 2 | Done (Great Expectations, not Pandera) |
| RR-07 | Clean and impute gaps | 2 | Done |
| RR-08 | Stratified 60/20/20 split | 2 | Done |
| RR-09 | Feature engineering | 3 | Done |
| RR-10 | Logistic regression and MLflow | 3 | Done |
| RR-11 | XGBoost, SHAP, calibration | 3 | Done (CatBoost released) |
| RR-12 | Fairlearn audit at 0.80 | 3 | Done; gate failed |
| RR-13 | PuLP offer optimizer | 4 | Done Dec 24 |
| RR-14 | FastAPI and dashboard | 4 | Done (Streamlit, not Power BI) |
| RR-15 | Evidently drift monitor | 4 | Done Dec 24 |
| RR-16 | Model card and pilot design | 4 | Done Dec 24 |

GitHub board: `docs/screenshots/final/project_board_github.png`; tickets are issues 1 to 16. They were loaded into GitHub on December 24.
Board picture: `docs/project_board.png`, drawn from this file by `scripts/draw_board.py`. Changes to tools are in `DECISION_LOG.md`.
