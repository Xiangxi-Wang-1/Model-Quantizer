# Project skills

Vetted on 2026-11-08. Installed locally for Codex in `.agents/skills`; lockfile records source hashes.

| Skill | Source | Installs observed | Repo stars | Why |
|---|---|---|---|---|
| find-skills | vercel-labs/skills | 4.3M | 38,582 | Requested skill discovery and vetting |
| huggingface-local-models | huggingface/skills | 2K | 11,303 | GGUF and local runtime guidance |
| huggingface-datasets | huggingface/skills | 2.6K | 11,303 | Future evaluation corpus discovery and inspection |

Sources: https://skills.sh/, https://skills.sh/huggingface/skills/huggingface-local-models,
https://skills.sh/huggingface/skills/huggingface-datasets and GitHub repository API star counts.
Searched Hugging Face, pytest, git workflow, official Python, data analysis and LLM skills.
Low-install official Python results were excluded; Azure deployment, UI and LLM fine-tuning skills
were out of scope. No unverified third-party search results were installed. Installed guidance never
authorizes model downloads or uploads. Skill CLI reported medium Snyk risk and zero Socket alerts;
review instructions before future use. No external dataset or model was downloaded.
