# StudySpark: GPT-2 Study Tip Generator

A Streamlit interface for the study-tip generation project in `Untitled4.ipynb`.
It loads the locally fine-tuned GPT-2 checkpoint when available and otherwise
uses the original GPT-2 model.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The first generation may download GPT-2 from Hugging Face and needs an internet
connection. The model runs on CUDA when available and otherwise on CPU.

## Use the fine-tuned checkpoint

The app looks for the notebook's checkpoint at
`lab_outputs/study_tip_gpt2` relative to this folder. Run the model training
cells in `Untitled4.ipynb` from this folder to create it. If the checkpoint is
stored elsewhere, enter its path in the app sidebar or set `STUDY_TIP_MODEL_DIR`
before launching Streamlit.
