"""Every decision threshold of the pipeline, with its value and the reason for it (PLAN_V2 task 5.4).

Dev runs were used to check these values, never the test splits. Most were set by reasoning and dev does not
contradict them; where dev cannot tell one value from another, the comment says so.
"""

from decimal import Decimal

# Amount tolerance between the declared amount and the repair estimate (C04-AMOUNT above it).
# 5 % absorbs a rounded figure or a small quote revision. On dev, dev-seed2 and photo dev the honest gaps are at most
# 3.75 % (144 claims) and the real mismatches at least 148 % (12 claims), so any value between gives the same result.
# 5 % is kept as the strictest round value. The data is synthetic: it cannot show where real claims would fall.
AMOUNT_TOLERANCE = Decimal("0.05")

# tau_fraud: a fraud score at or above this routes the claim to fraud_review (R4) even with no material finding.
# Rule weights: a material finding scores 0.60, a minor one 0.15; the statistical prior is capped at 0.35.
# With these, the prior plus up to four minor findings stays below 0.70 (four: 1 - 0.85^4 * 0.65 = 0.66), so a claim
# is not sent to fraud_review on history and a few small discrepancies: it needs a material one or many minor ones.
# A material finding already routes the claim by itself (risk_level high), so the threshold only acts on combinations.
# On dev every claim without a material finding scored 0.0, so the threshold changes no dev outcome.
FRAUD_REVIEW_THRESHOLD = 0.70

# Noisy-OR weights per finding severity, the prior's cap and the score cap.
# 0.60 for material: one material finding stays below tau_fraud by itself as a score (it routes through the finding,
# not the score), two material findings give 0.84. 0.15 for minor: eight minor findings would be needed to reach
# tau_fraud (1 - 0.85^8 = 0.73), so a messy but honest claim is not scored as risky. The prior is capped at 0.35 so a statistical signal
# about the policyholder can never route a claim on its own (no accusation from history). The score is capped at
# 0.95: the pipeline never claims certainty of fraud.
FINDING_WEIGHTS = {"material": 0.60, "minor": 0.15}
PRIOR_WEIGHT_CAP = 0.35
SCORE_CAP = 0.95

# tau_conf: a covered decision is paid automatically only if every cited fact has at least this confidence;
# below it the claim goes to human_review (R6).
# On dev every claim that reached R5 cited facts of confidence 1.0 (form fields, and estimate fields grounded
# verbatim in the document), so no dev outcome depends on the value. 0.75 is kept as a floor: any fact the pipeline
# is less than 3-in-4 sure of must not lead to a payment without a human.
# The same floor applies to the arbiter's own confidence: the second key counts as agreement only at >= 0.75.
CONFIDENCE_THRESHOLD = 0.75

# Vision confidence floor: an image finding (NO-VISIBLE-DAMAGE, PARTS-MISMATCH on photos) is material only when every
# image involved has at least this confidence, else it is minor.
# On 157 distinct dev drawings the vision model named the damaged part in 82 % of images at confidence >= 0.70 and in
# 45 % below it. The 10 dev photos are all right on both sides of the floor, so they neither support nor contradict it.
VISION_CONFIDENCE = 0.70

# Severity from the largest damage mask area (fraction of the image), detector path.
# Calibrated on our VehiDE val split (never the test photos): VehiDE has no severity labels, so the largest detected
# mask area is split 40/40/20 into minor/moderate/major (p40 = 0.0498, p80 = 0.2718 over 230 photos). Moved here
# unchanged from agents/image_input.py.
MODERATE_MASK_AREA = 0.05
MAJOR_MASK_AREA = 0.27
