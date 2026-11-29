---
inclusion: always
---

# Engineering standards

These standards apply to all code, tests, configuration, and documentation in this repository.

## Python environment

- Use the project environment at `.venv/` (git-ignored), built on Python 3.11. Call its interpreter explicitly: `.\.venv\Scripts\python.exe -m pip ...`.
- Do not use the bare `python` command on this machine. It resolves to another project's environment (`D:\ProjectAlice\venv`).
- If `.venv/` is lost, rebuild it from the base interpreter `D:\Python311\python.exe`.
- Pass `--no-cache-dir` to pip. The C: drive has little free space, and the pip cache lives there by default.

## Dependencies

- Add a dependency only when code needs it. Keep the list short.
- Experiments are CPU-compatible. Use the CPU build of PyTorch for now, installed from `https://download.pytorch.org/whl/cpu`. This machine has no CUDA-capable GPU.
- Pin the exact version of every direct dependency.
- Add a pinned requirements file in the same commit as the first code that needs packages. Confirm that a fresh `.venv` installs from it.

## Code

- Write modular, readable Python. Keep functions short and names specific. Do not add abstractions that the current task does not need.
- Keep experiment configuration in explicit, versioned files. Do not hide experiment parameters in defaults.
- Pass random seeds explicitly. Seed Python, NumPy, and PyTorch in every entry point.
- Enable deterministic algorithms (`torch.use_deterministic_algorithms(True)`) where PyTorch supports them, and record the setting in run records. Confirm same-seed repeatability before relying on it.
- Start with PyTorch on CPU. Optimize only when a measurement shows a need.

## Tests and validation

- Every change that adds mathematical operations or experiment utilities includes automated tests for them, under `tests/`.
- Run the tests and a short smoke run before any expensive experiment.
- Tests must not need network access or data that is not in the repository.
- Keep small test fixtures under `tests/fixtures/`. That folder is not git-ignored.

## Data, secrets, and large files

- Never commit secrets, credentials, `.env` files, datasets, virtual environments, or model checkpoints. The `.gitignore` covers these paths.
- Commit small raw measurement files (CSV or JSON) so the record stays in Git.
- Keep large raw outputs out of Git. Record each file's path and SHA-256 hash in its run record.
- Prefer D: for datasets, caches, environments, and experimental storage. Keep C: free where possible.

## Git

- Preserve history. Do not rewrite history, force-push, or run `git reset --hard` unless the user asks for it.
- Do not commit or push without the user's approval. Show the file list, the diff summary, and the proposed commit message first.
- Keep each commit to one logical change.
- Do not edit existing research documents except to append run records. The research workspace owns their content.

## Documentation

- Document every material change. Engineering documentation goes in `docs/`. Run records go in `research/research_log.md`.
- After each change, update the documents it affects. Remove statements that are no longer true.

## Working boundaries

- Do not begin CC-001A implementation until the protocol decisions listed in `.kiro/steering/project-context.md` are recorded.
- Ask before deleting, overwriting, or moving any file you did not create in the current task.
- Ask before any hard-to-reverse action: commits, pushes, deletions, permission changes, or uploading data off this machine.
