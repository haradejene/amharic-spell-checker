# Contribution Guidelines — Group 11

This document explains how Group 11 members collaborate on the **Amharic Spell Checker and Homophone-Aware Correction** repository using Git and GitHub.

---

## 1. Assigned Feature Branches

Each member must do all development work on their assigned feature branch and never push unfinished code directly to `main`:

| Member | Branch Name |
|---|---|
| Hermela Kassahun | `feature/data-processing` |
| Tsion Birhanu | `feature/error-generation` |
| Hara Dejene | `feature/baseline-spell-checker` |
| Keneni Asefa | `feature/context-correction` |
| Betselot Tigistu | `feature/evaluation` |
| Ekram Abdu | `feature/interface-integration` |

---

## 2. File Ownership Policy

Avoid editing files assigned to another group member without coordinating first.

Why this matters:
- **Prevents merge conflicts:** When two members modify the same file on separate branches, merging creates manual conflict resolution overhead.
- **Preserves clean module boundaries:** Every module communicates through shared function contracts defined in `src/`. As long as function signatures stay consistent, everyone's code works together seamlessly.
- **Clear accountability:** GitHub Pull Request reviews stay focused and easy to verify.

If you need a change in a teammate's module (for example, an extra helper or parameter), open an issue or message the owner before editing their file.

---

## 3. Standard Git Workflow

### Step 1: Clone the repository
```bash
git clone https://github.com/haradejene/amharic-spell-checker.git
cd amharic-spell-checker
```

### Step 2: Create or switch to your feature branch
Make sure your local `main` is up to date first:
```bash
git checkout main
git pull origin main
git checkout -b feature/your-branch-name
```
If the branch already exists locally, switch with:
```bash
git checkout feature/your-branch-name
```

### Step 3: Make changes and run tests locally
Before committing, verify code quality and unit tests:
```bash
ruff check src tests app
pytest -v
```

### Step 4: Stage and commit regularly
Write clear, descriptive commit messages:
```bash
git status
git add path/to/your/changed_files.py
git commit -m "Implement Amharic text cleaning and Unicode preservation"
```

### Step 5: Push your branch to GitHub
```bash
git push -u origin feature/your-branch-name
```

### Step 6: Open a Pull Request (PR)
1. Go to the repository on GitHub.
2. Click **Compare & pull request** for your branch (`feature/...` -> `main`).
3. Summarize what you changed, which tests passed, and tag at least one teammate for review.
4. Wait for review approval and passing GitHub Actions checks before merging into `main`.

---

## 4. Resolving Merge Conflicts

If GitHub reports a conflict between your branch and `main`:

1. Fetch the latest `main` branch:
   ```bash
   git checkout main
   git pull origin main
   ```
2. Switch back to your feature branch and merge `main` into it:
   ```bash
   git checkout feature/your-branch-name
   git merge main
   ```
3. Open any conflicted files (marked with `<<<<<<<`, `=======`, `>>>>>>>`) and carefully keep the intended code from both sides. If a conflict occurs in someone else's file, coordinate with that member before finalizing.
4. Re-run tests to verify nothing broke:
   ```bash
   pytest -v
   ```
5. Commit the resolved merge and push:
   ```bash
   git add .
   git commit -m "Resolve merge conflicts with main"
   git push origin feature/your-branch-name
   ```
