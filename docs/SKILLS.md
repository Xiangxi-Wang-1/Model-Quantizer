# Project skills

Vetted on 2026-11-08. Installed locally for Codex in `.agents/skills`; lockfile records source hashes.

| Skill | Source | Installs observed | Repo stars | Why |
|---|---|---|---|---|
| find-skills | vercel-labs/skills | 4.3M | 38,582 | Requested skill discovery and vetting |
| huggingface-local-models | huggingface/skills | 2K | 11,303 | GGUF and local runtime guidance |
| huggingface-datasets | huggingface/skills | 2.6K | 11,303 | Future evaluation corpus discovery and inspection |
| design-taste-frontend | Leonxlnx/taste-skill | 748.9K | 112,029 | Requested UI/UX redesign, typography, palette and responsive review |

Sources: https://skills.sh/, https://skills.sh/huggingface/skills/huggingface-local-models,
https://skills.sh/huggingface/skills/huggingface-datasets and GitHub repository API star counts.
Searched Hugging Face, pytest, git workflow, official Python, data analysis and LLM skills.
Low-install official Python results were excluded; Azure deployment, UI and LLM fine-tuning skills
were out of scope. No unverified third-party search results were installed. Installed guidance never
authorizes model downloads or uploads. Skill CLI reported medium Snyk risk and zero Socket alerts;
review instructions before future use. No external dataset or model was downloaded.

The user-requested [Taste skill](https://www.tasteskill.dev/) is by Leon Lin; the project
participates in Vercel's Open Source Program. Installed locally for Codex; its source hash is in
skills-lock.json. The 35 MB design-tool asset kit and browser profiles are gitignored; the app's
CSS and licensed local Geist font are tracked. Restore the tooling with:

```powershell
npx skills add Leonxlnx/taste-skill -a codex -y
```

The installer reported Critical Gen risk, zero Socket alerts and medium Snyk risk for this skill.
Its instructions and browser scripts were read before use. Only the local design/checking workflow
was used; it did not authorize external deployment, communications or credential access.
