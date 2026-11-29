# Engineering standards

These standards apply to all code, tests, configuration, and documentation in this repository. They do not depend on a particular editor, assistant, or development provider. Commands are shown for Windows PowerShell, with macOS and Linux equivalents where they differ.

## Python environment

- Use the project environment at `.venv/`, built on Python 3.11. `.gitignore` excludes it from version control.
- Call the environment's interpreter explicitly:
  - Windows (PowerShell): `.\.venv\Scripts\python.exe -m pip ...`
  - macOS and Linux: `.venv/bin/python -m pip ...`
- Do not rely on an unrelated interpreter found on the PATH. Confirm which interpreter a command uses before installing packages.
- If `.venv/` is lost, rebuild it from a Python 3.11 base interpreter. Record that interpreter's path and version in the environment notes.
- Pass `--no-cache-dir` to pip when the drive that holds the pip cache has little free space.

## Dependencies

- Add a dependency only when code needs it. Keep the list short.
- Experiments are CPU-compatible. Use the CPU build of PyTorch for now, installed from `https://download.pytorch.org/whl/cpu`. The reference environment has no CUDA-capable GPU (see `docs/project-context.md`).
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

- Never commit secrets, credentials, `.env` files, datasets, virtual environments, or model checkpoints. `.gitignore` covers these paths.
- Commit small raw measurement files (CSV or JSON) so the record stays in Git.
- Keep large raw outputs out of Git. Record each file's path and SHA-256 hash in its run record.
- Store datasets, caches, environments, and experimental outputs on the drive with the most free space. On the reference machine, that is D:. Keep the system drive free where possible.

## Git

- Preserve history. Do not rewrite history, force-push, or run `git reset --hard` unless the repository owner asks for it.
- Do not commit or push without the repository owner's approval. Show the file list, the diff summary, and the proposed commit message first.
- Keep each commit to one logical change.
- Do not edit existing research documents except to append run records. The research workspace owns their content.
- Keep local, tool-specific configuration out of version control. Exclude it in `.git/info/exclude`, not in `.gitignore`, so that the public ignore rules stay tool-neutral.

## Documentation

- Document every material change. Engineering documentation goes in `docs/`. Run records go in `research/research_log.md`.
- After each change, update the documents it affects. Remove statements that are no longer true.
- Do not name a specific AI coding assistant, editor, or model provider in tracked files, except where it is a real dependency, a citation, or required attribution.

## Working boundaries

- Do not begin CC-001A implementation until the protocol decisions listed in `docs/project-context.md` are recorded.
- Get the repository owner's approval before deleting, overwriting, or moving any file you did not create in the current change.
- Get explicit approval before any hard-to-reverse action: commits, pushes, deletions, permission changes, or uploading data off the machine.
