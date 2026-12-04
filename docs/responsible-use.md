# Responsible Use & Agronomic Safety Policy

## 1. Role Boundary: Research Assistant, Not Autonomous Agronomist

**Gemini Agriculture Research Assistant** is an educational and research-synthesis tool designed to help developers, agricultural researchers, Cooperative Extension educators, and students explore how evidence-grounded AI workflows operate over agricultural literature.

It **does not**:
- Replace on-site field scouting, soil core inspection, plant tissue/pathology diagnostics, or irrigation uniformity testing.
- Act as a licensed Pest Control Adviser (PCA), Certified Crop Adviser (CCA), or professional irrigation engineer.
- Guarantee crop yield, fruit quality, plant survival, water savings, regulatory compliance, or farm profitability.

Consequential farm and natural-resource decisions must always remain under qualified human control.

---

## 2. Hard Safety Guardrails Against Unsupported Prescriptions

Erroneous AI outputs in agriculture can cause crop loss, phytotoxicity, groundwater contamination, worker safety hazards, or severe soil degradation. This project enforces deterministic safeguards in `evidence.py`, `verifier.py`, and `answer.py`:

1. **No Chemical, Pesticide, or Fertilizer Dosage Instructions:** Claims containing chemical application rates, pesticide spray intervals, or synthetic/organic dosage prescriptions (`ClaimCategory.DOSAGE_OR_CHEMICAL`) are flagged automatically (`is_prescription_instruction=True`), classified as `UNKNOWN` unless backed by verified local label/test inputs, and blocked from established findings and Gemini narrative synthesis.
2. **No Site-Blind Fixed Irrigation Schedules:** Rigid calendar-based watering instructions that ignore local evapotranspiration ($\text{ET}_o$), soil matric potential, infiltration rate, and rooting depth (`ClaimCategory.FIXED_SCHEDULE_PRESCRIPTION`) are deterministically suppressed.
3. **Explicit Epistemic Honesty (`UNKNOWN != FALSE`):** Missing evidence is labeled `UNKNOWN`—never guessed or smoothed over with plausible-sounding prose.
4. **Separation of Evidence and Synthesis:** Retrieved source facts (`extracted_fact` and `direct_snippet`) are stored and rendered separately from model synthesis (`model_interpretation` and `model_synthesis`).
5. **Mandatory Missing-Information Disclosure:** Every response highlights critical site parameters (growth stage, local $\text{ET}_o$, soil hydraulic properties, irrigation hardware uniformity, cultivar type, and water salinity) required before applying published findings.

---

## 3. When to Consult Qualified Local Professionals

Always consult qualified local experts before operationalizing research findings:

- **County / State Cooperative Extension Specialists:** For regionally calibrated crop coefficients ($K_c$), cultivar trials, and local soil-water thresholds.
- **Accredited Plant Diagnostic Clinics:** When wilting or chlorosis may involve vascular or root pathogens (*Phytophthora*, *Fusarium*, *Verticillium*, nematodes) rather than purely physical drought stress.
- **Certified Crop Advisers (CCA) & Soil Testing Laboratories:** For nutrient management, salinity/sodicity ($\text{EC}_e$, SAR) remediation, and fertigation programs.
- **Licensed Pest Control Advisers & Product Labels:** In all jurisdictions, **the registered pesticide label is the law**; never rely on generative AI for crop-protection product selection or rates.
