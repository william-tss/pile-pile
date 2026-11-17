@AGENTS.md

## Contesto del nostro progetto

- **Track scelto: F** — continued pretraining del checkpoint 50B su testo italiano, misurando la dimenticanza dell'inglese ed eventualmente usando un replay di dati inglesi.
- **Hardware:** sviluppo e test su Mac M5 (CPU/MPS, solo modelli minuscoli). I run veri si fanno su una RTX 3090 noleggiata a ore: minimizzare il tempo GPU e verificare tutto il possibile prima in locale.
- **Siamo principianti nel dominio:** spiegare le scelte tecniche in modo semplice, in italiano.
- **Regole fisse:**
  - non modificare mai i file in `baselines/`;
  - non usare `--resume` per iniziare l'adattamento (l'adattamento è una nuova fase di training che carica i pesi pretrained, non la ripresa di un run);
  - non inventare risultati, punteggi, tempi GPU o run completati.
- Registrare ogni run in `notes/LEDGER.md`.
