# ThoughtLink — Deploy su Cloud Run (step-by-step)

## Prerequisiti
- Account Google con billing attivo (free tier basta)
- I file del progetto in locale

---

## Step 1 — Crea progetto GCP (se non ne hai uno)

1. Vai su https://console.cloud.google.com
2. In alto, clicca il dropdown del progetto → "New Project"
3. Nome: `thoughtlink-bci` → Create
4. Selezionalo come progetto attivo

---

## Step 2 — Prepara la cartella di deploy in locale

Crea questa struttura (copia solo ciò che serve a Streamlit):

```
thoughtlink-deploy/
├── Dockerfile
├── requirements.txt
├── .dockerignore
├── app/
│   └── app.py
└── thoughtlink_system/
    ├── stage1_models.pkl
    ├── stage1_models_calibrated.pkl
    ├── bdt_config.json
    ├── demo_data.npz
    ├── scenario_data.npz
    └── umap_interpretability_story.png
```

---

## Step 3 — Carica su Cloud Shell

1. Apri Cloud Shell (icona `>_` in alto a destra nella console GCP)
2. Nel terminale Cloud Shell, clicca i 3 puntini → "Upload folder"
3. Seleziona la cartella `thoughtlink-deploy/`
4. Aspetta che finisca l'upload

Oppure, se preferisci, zippa la cartella e:
- Upload del .zip con "Upload file"
- `unzip thoughtlink-deploy.zip`

---

## Step 4 — Deploy su Cloud Run

Nel terminale Cloud Shell:

```bash
# Entra nella cartella
cd thoughtlink-deploy

# Verifica che ci sia tutto
ls -la
ls -la app/
ls -la thoughtlink_system/

# Imposta il progetto (se non è già selezionato)
gcloud config set project thoughtlink-bci

# Deploy! Questo comando fa tutto: build, push, deploy
gcloud run deploy thoughtlink \
    --source . \
    --port 8501 \
    --allow-unauthenticated \
    --region europe-west1 \
    --memory 1Gi \
    --timeout 300

# Se ti chiede di abilitare API (Artifact Registry, Cloud Build, Cloud Run),
# rispondi Y a tutto.
```

Dopo 3-5 minuti ti darà un URL tipo:
`https://thoughtlink-xxxxx-ew.a.run.app`

Quello è il tuo endpoint pubblico!

---

## Step 5 — GCS bucket per il dataset

Sempre da Cloud Shell:

```bash
# Crea il bucket
gcloud storage buckets create gs://thoughtlink-bci-data --location=europe-west1

# Upload del dataset (prima caricalo su Cloud Shell come al punto 3)
gcloud storage cp kernelco_dataset.zip gs://thoughtlink-bci-data/

# Rendi pubblico in lettura
gcloud storage buckets add-iam-policy-binding gs://thoughtlink-bci-data --member=allUsers --role=roles/storage.objectViewer
```

URL pubblico del dataset:
`https://storage.googleapis.com/thoughtlink-bci-data/kernelco_dataset.zip`

---

## Troubleshooting

**"Permission denied" o "Billing not enabled"**
→ Vai su console → Billing → collega un account di fatturazione al progetto

**Build fallisce per memoria**
→ Aggiungi `--memory 2Gi` al comando deploy

**App non risponde**
→ Controlla i log: `gcloud run services logs read thoughtlink --region europe-west1`

**Port mismatch**
→ Cloud Run inietta la variabile PORT. Il Dockerfile la usa: `${PORT:-8501}`

---

## Costi stimati
- Cloud Run free tier: 2 milioni di request/mese, 360k vCPU-sec
- Per una demo hackathon: essenzialmente gratis
- GCS: primi 5GB gratis
