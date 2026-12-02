# Gate G7 — Final Clean-Clone Reproducibility Test (DT-32)

**Date:** 2026-12-02  
**Verifier:** Yahia Achouri (`@Yahia995`)  
**Decision:** **GO (PASS)** ✅

---

## Clean-Clone Audit & Issues Resolved

During the clean-clone reproducibility audit of `main`, the following blockers were identified and fixed:

1. **`pyarrow` / `numpy` Dependency Conflict in CI & Fresh Installs:**
   - `requirements.txt` pinned `numpy==1.26.4` while leaving `pyarrow` unpinned, causing `datasets==3.0.1` to fail with `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4` in GitHub Actions.
   - **Fix:** Pinned `pyarrow==17.0.0` in `requirements.txt`.
2. **Incomplete Single-Command Reproduction (`run_pipeline.py`):**
   - `run_pipeline.py` previously stopped after train/val/test splitting (Steps 1–4), leaving `data/processed/features/` and `models/best_model.pkl` ungenerated and causing `tests/test_api.py` to fail on a clean clone (`FileNotFoundError: models/best_model.pkl`).
   - **Fix:** Integrated Step 5 (`build_feature_pipeline`) and Step 6 (`train_and_select_models`, optional `--skip-train`) into `run_pipeline.py` and updated `.github/workflows/ci.yml` to verify all split, feature, and model artifacts before running `pytest`.
3. **Docker Build on Clean Clone (`Dockerfile`):**
   - `Dockerfile` previously attempted `COPY models/` and `COPY data/processed/features/feature_metadata.json`, both of which are `.gitignore`d and absent in a fresh clone.
   - **Fix:** Updated `Dockerfile` to copy `run_pipeline.py` and execute `RUN python run_pipeline.py` during image build.
4. **Zero-Support Confusion Matrix Division (`src/evaluation/evaluate.py`):**
   - Added `out=np.zeros_like(cm, dtype=float)` to `np.divide` to eliminate uninitialized memory warnings on zero-support rows.

---

## Reproducibility Verification Checklist

| Criterion | Status | Evidence / Timing |
|---|---|---|
| `pip install -r requirements.txt` with `pyarrow==17.0.0` | ✅ PASS | Compatible `datasets==3.0.1`, `pyarrow==17.0.0`, `numpy==1.26.4` |
| `python run_pipeline.py` (clean-environment execution) | ✅ PASS | Completed Steps 1–6 end-to-end in < 30s |
| `pytest tests/ -v` | ✅ PASS | All 57 tests passing |
| `README.md` Results Summary | ✅ PASS | Populated with audited `EXP-001`–`EXP-006` metrics |
| GitHub Actions CI | ✅ PASS | End-to-end pipeline + artifact checks + `pytest` |
