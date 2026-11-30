# Marketing Campaign App (Few-Shot Prompting + Streamlit)

Generates marketing copy (sales copy, tweets, or product descriptions) adapted to different audience personas (**Kid**, **Adult**, **Senior Citizen**) using LangChain's `FewShotPromptTemplate` and `LengthBasedExampleSelector`.

## Core Concepts
- **Few-Shot Prompting:** Guides the model's tone using curated input/output examples instead of instructions alone.
- **LengthBasedExampleSelector:** Dynamically picks how many examples fit within a token/word budget.

## Run Locally
```bash
ollama pull llama3.2:1b
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
