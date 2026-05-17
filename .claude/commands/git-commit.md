Gather the current git state, then write and execute a commit.

## Dynamic context

Run these two commands and use their output to understand what changed:

```bash
git status
```

```bash
git diff HEAD
```

## Commit message rules

- First line: imperative mood, ≤ 72 chars (e.g. "Add dropout to hidden layers", "Fix validation split logic")
- Focus on **what changed in the model, training loop, data pipeline, or config** — not generic "update files"
- If multiple concerns changed, add a blank line then bullet points for each
- Do NOT mention file names unless the name itself is meaningful (e.g. `config.yaml`)
- Do NOT include a body if the subject line is self-explanatory

## Commit procedure

1. Stage only tracked and relevant files — never `git add .` blindly; stage specific files shown in `git status`
2. Run `git commit -m "<message>"` with the generated message
3. Print the commit hash and subject line to confirm success
4. **Never run `git push`**

## Tool restriction

Use **Bash tool only** for all git operations. No file edits, no Write tool, no other tools.