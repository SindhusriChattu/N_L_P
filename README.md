# AI Legal Clause Risk Analyzer

## Project meaning

The AI Legal Clause Risk Analyzer is an educational NLP application that reads a legal clause and identifies linguistic patterns that may indicate contractual risk.

It does not decide whether a contract is legally valid. It performs first-level text screening and explains which configured linguistic patterns caused a clause to be flagged.

## Important mentor constraint

This project intentionally uses ONLY classical NLP and deterministic rules.

Used:
- Text cleaning
- Sentence segmentation
- Tokenization
- Stopword removal
- Stemming
- Keyword frequency
- Pattern matching
- Lightweight rule-based entity extraction
- Rule-based risk scoring
- Sentence-level flagging
- Explainable output

Not used:
- Machine learning classifiers
- Deep learning
- Transformers
- LLMs
- RAG
- Vector databases
- Embeddings
- External legal APIs

## Files

- `app.py` - Streamlit user interface and application flow.
- `nlp_engine.py` - Main NLP preprocessing, pattern detection, scoring, and explanation logic.
- `requirements.txt` - Python dependencies.
- `README.md` - Project documentation.
- `sample_clauses.txt` - Sample inputs for testing.
- `.gitignore` - Files that should not be uploaded to Git.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment

Recommended: Streamlit Community Cloud.

1. Create a GitHub repository.
2. Upload `app.py`, `nlp_engine.py`, `requirements.txt`, `README.md`, `sample_clauses.txt`, and `.gitignore`.
3. Open Streamlit Community Cloud.
4. Select the repository and branch.
5. Set the main file to `app.py`.
6. Deploy.

No API key or secret is required.

## Risk logic

Each risk category has:
- patterns
- a weight
- an explanation

Example:
- `unlimited liability` -> Liability Risk
- `terminate at any time` -> Termination Risk
- `assign all intellectual property` -> Intellectual Property Risk
- `personal data` -> Data Privacy Risk
- `non-compete` -> Non-Compete / Restriction Risk
- `exclusive jurisdiction` -> Dispute / Jurisdiction Risk

The matched indicators receive deterministic scores.

Current thresholds:
- 0-5 -> LOW
- 6-11 -> MEDIUM
- 12+ -> HIGH

These thresholds are project rules, not legal standards.

## Limitations

The system does not understand legal context like a lawyer. A word or phrase can be safe or risky depending on the full agreement, jurisdiction, definitions, exceptions, and surrounding clauses.

The project should therefore be presented as an NLP-based clause screening and explainability system, not as an autonomous legal decision-maker.
