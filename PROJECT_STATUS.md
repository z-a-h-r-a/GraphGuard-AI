# PROJECT_STATUS — Day 03 · GraphGuard AI (Graph ML fraud detection)

**Statut : TERMINÉ** — 13/12/2026 · seed 42 · CPU only

## 1. Ce qui est livré

| Bloc | Contenu |
|---|---|
| `src/` | data (download, preprocessing, graph_builder), graph (visualization, community), models (logistic regression, XGBoost, GCN, GraphSAGE), training (train_baseline, train_gnn, evaluation), explainability, inference (`FraudPredictor`) |
| `app/` | Streamlit 5 pages : Dashboard, Graph Explorer, Model Laboratory, Fraud Detection, About |
| `tests/` | 47 tests (metrics, inference, predictor, preprocessing, model shapes, report generation, points d'entrée Streamlit) |
| `docs/` | `dataset.md`, `methodology.md`, `architecture.md` (diagramme Mermaid) |
| `notebooks/` | `01_graph_exploration.ipynb` — exécuté de bout en bout (8/8 cellules) |
| `outputs/` | 11 figures PNG, 7 fichiers métriques JSON, `reports/experiment_report.md` (artefacts commités) |
| Infra | `Makefile` + `scripts/pipeline.ps1`, `Dockerfile` + `docker-compose.yml`, `requirements.txt`, `ruff.toml`, `.github/workflows/ci-day03.yml` |

## 2. Résultat mesuré (test t42–t49, 8 841 labellisés / 408 illicites)

| modèle | accuracy | precision | recall | F1 | ROC-AUC | **PR-AUC** | train (s) | inf. (ms/1k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | 0.9667 | 0.7007 | 0.4877 | 0.5751 | 0.8396 | **0.5525** | 11.0 | 2.70 |
| **GraphSAGE** | 0.9378 | 0.3650 | 0.4706 | 0.4111 | 0.8788 | **0.4244** | 152.3 | 1.25 |
| **GCN** | 0.9315 | 0.3167 | 0.4191 | 0.3608 | 0.8500 | **0.3504** | 181.5 | 1.17 |
| Logistic Regression | 0.7282 | 0.1237 | 0.8039 | 0.2144 | 0.8548 | **0.1968** | 2.5 | 2.30 |

Conclusion honnête : les GNN battent nettement la baseline linéaire (+116 % de
PR-AUC pour GraphSAGE) mais **ne battent pas XGBoost** sur ce jeu de données.
Les métriques sont déterministes run-to-run (re-vérifié : deux entraînements
consécutifs donnent PR-AUC identique) ; les temps fluctuent avec la charge.

Reproduction : `python -m src.training.train_baseline` (deux exécutions
consécutives donnent les mêmes PR-AUC) → `python -m src.training.evaluation`.

## 3. Vérifications passées

| Vérification | Résultat |
|---|---|
| `python -m ruff check src app tests scripts` | All checks passed |
| `python -m ruff format` | 42 fichiers conformes |
| `python -m pytest tests -q` | **47 passed** — et `outputs/` resté intact (vérifié par diff d'empreintes avant/après) |
| AppTest Streamlit (`app/app.py` + 5 pages) | **6/6 OK**, 0 exception |
| **Vraie session navigateur** (Chrome headless, 6 URL × 2 cibles) | **6/6 OK** en local (`streamlit run`) **et** dans le conteneur Docker — contenu propre de chaque page, 0 traceback, 0 « Page not found » |
| `docker build -t graphguard-ai:latest .` | succès (image CPU) |
| `docker compose up -d` + `/_stcore/health` | `ok`, conteneur `healthy` |
| 4 modèles chargés dans le conteneur | LR, XGBoost, GCN, GraphSAGE → `predict_proba` OK |
| `docker compose config` | valide |
| Notebook `01_graph_exploration.ipynb` | exécuté, 8/8 cellules sans erreur |

## 4. Bugs réels corrigés pendant le chantier

1. **`app` importé comme module** — insertion de `ROOT` dans `sys.path` au lieu
   de `ROOT/app`, ce qui faisait shadow `app/` (7 fichiers corrigés).
2. **Plotly 6** : `hoverlabel.border_color` n'existe pas → `bordercolor`
   (3 pages plantaient à l'exécution).
3. **`write_experiment_report` écrivait `comparison.json` dans le dossier
   global** : la suite de tests écrasait l'artefact commité avec une ligne
   fictive `demo`. Paramètre `metrics_dir` ajouté + test de non-régression
   (l'artefact réel doit rester identique octet pour octet).
4. **Sémantique du temps d'inférence** : `inference_time_s` valait
   « par échantillon » pour les baselines et « passe complète » pour les GNN ;
   `inference_time_s_per_1k` (la colonne publiée) est standardisée en
   « secondes pour 1 000 prédictions » des deux côtés, et le total brut est
   désormais stocké pour les baselines.
5. **`neighborhood()`** : paramètre `name` non défini → `model_name` explicite
   avec sélection automatique du premier modèle entraîné.
6. Avertissement tensor non-inscriptible dans `_run_gnn`, crash de
   `write_experiment_report` sur clés absentes, note de split obsolète
   (désormais pilotée par `src/config.py`).
7. **`'app' is not a package` au lancement réel** — `streamlit run` préfixe
   `sys.path` avec le dossier du script (`streamlit/bootstrap.py:59`), donc
   `app/app.py` écrasait le package `app` ; la garde `if str(ROOT) not in
   sys.path` ne s'activait pas car le CWD y était déjà. Correction : racine
   forcée en position 0 + retrait du dossier qui fait ombre + purge de
   `sys.modules["app"]` (6 fichiers d'entrée), + test de non-régression
   `tests/test_app_entrypoints.py` qui rejoue l'ordre exact de `sys.path`
   de Streamlit en sous-processus — **l'AppTest seul ne détectait pas ce bug**.

## 5. Limites connues (documentées dans le README §8)

- Split temporel unique (pas de validation croisée temporelle) — le classement
  des modèles pourrait bouger sur une autre fenêtre de test.
- Setting **transductif** pour les GNN : le graphe complet est visible à
  l'entraînement, seuls les masques de labels sont respectés.
- Les 166 features contiennent déjà des agrégations à 1 voisinage : le modèle
  tabulaire « voit » partiellement le graphe, ce qui explique son avantage.
- Timings CPU variables selon la charge machine (±×2).
- Pas de déploiement temps réel : l'app est une démo locale (lecture seule).

## 6. Non fait / pistes suivantes (README §11)

- Validation croisée temporelle + calibration (diagramme de fiabilité, Brier).
- Modèles inductifs (GraphSAINT / sampling) et features temporelles enrichies.
- Serving asynchrone (FastAPI) + détection de drift.
- Captures d'écran de l'app (placeholders `<!-- screenshot -->` dans le README).

## 7. Commandes

```powershell
python -m pip install -r requirements.txt
python -m src.data.download && python -m src.data.preprocessing
python -m src.training.train_baseline
python -m src.training.train_gnn --model gcn      # puis graphsage
python -m src.training.evaluation
python -m streamlit run app/app.py                # http://localhost:8501
python -m pytest tests -q && python -m ruff check src app tests scripts
docker compose up -d --build                       # http://localhost:8501
```
