# Architecture Decision Records

Files are `NNNN-title.adr` (Markdown). Lower numbers are implemented first, one PR each
(the ADR flips to Accepted in the PR that implements it, after your approval).
System-level and backend decisions live in `jobradar/docs/adr/`.

| # | Decision | Status |
|---|---|---|
| [0001](0001-python-service-stack.adr) | Python service stack: FastAPI, Pydantic, uv, one small image | Accepted |
| [0002](0002-hybrid-matching.adr) | Matching: deterministic rules and taxonomy, plus one small embedding dimension | Accepted |
| [0003](0003-evaluation.adr) | Evaluation: a labeled set you grade, fixed metrics, a CI regression gate | Accepted |
| [0004](0004-mlflow-model-versions.adr) | Model versions in MLflow: `matcher train` registers, `matcher promote` moves `champion` | Accepted |
| [0005](0005-skill-evidence.adr) | Skills: few known skills are weak evidence, none is a mismatch | Accepted |
| [0006](0006-eligibility-languages-relocation.adr) | Eligibility: languages, relocation, remote regions and visa sponsorship | Accepted |
| [0007](0007-cross-encoder-role-fit.adr) | Role fit: a pretrained cross-encoder reranker as the main relevance signal | Accepted |
| [0008](0008-work-authorization-requirements.adr) | Work authorization: country, citizenship and clearance requirements, remote jobs included | Accepted |
