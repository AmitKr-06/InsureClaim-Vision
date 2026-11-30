
## 09F: Independent Test Evaluation — SKIPPED

**Status:** Not performed in this version.

**Why:** The 120-image test set was drawn in `label_queue.csv` (set="test") 
but never labeled with the 3-pass protocol. Without labeled test images, 
no independent test evaluation is possible.

**What this means:**
- All metrics in Notebook 09 are **cross-validation** (5-fold on 262 dev images)
- No truly held-out evaluation
- **The model's reported performance is likely optimistic** by 2-5 percentage points 
  (this is typical CV vs true test gap)

**What would fix it:**
1. Label the 120 test images (same 3-pass protocol, ~1.5 hours)
2. Resolve consensus
3. Evaluate final model (CatBoost @ threshold 0.3) once on test set
4. Report precision, recall, F1, ROC-AUC, PR-AUC on held-out

**Current best honest estimate:**
- CV recall: 0.872 (95% CI roughly 0.79-0.93 based on fold variance)
- CV precision: 0.510
- CV ROC-AUC: 0.810

**Recommendation for portfolio:**
Either complete the test labeling OR clearly state:
"The model achieves 0.87 CV recall on 262 development images. Independent 
test evaluation is pending labeling of 120 held-out images."
