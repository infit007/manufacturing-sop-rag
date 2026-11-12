# THINKING.md — Shop Floor AI Copilot

## 1. Understand the User

### Persona: Shop Floor Shift Supervisor (e.g., "Rajesh")
* **Role & Environment:** Oversees 15–30 machine operators across assembly, CNC turning, and inspection stations at the Kaveri Precision Components Hosur Plant. Works in a noisy, fast-paced environment (75–85 dB) wearing safety glasses, boots, and gloves.
* **Goals:** Maintain target throughput, resolve machine stops immediately, prevent safety accidents, and ensure incoming/outgoing parts meet quality standards.
* **Pain Points Today:**
  - Standard Operating Procedures (SOPs) and manuals are scattered in binders or buried in desktop folders.
  - When an alarm sounds or a part arrives from a subcontractor, finding the exact parameter (e.g., torque spec, bore tolerance) takes 10+ minutes of walking back to a computer terminal.
  - Risk of using outdated procedures (e.g., using Rev 03 of a QC SOP when Rev 04 is the active standard).
  - High stress: operators look to the supervisor for rapid answers while machine downtime accrues costs.

---

## 2. User Journey (Initial Human Draft)

**Scenario:** Operator on TX-200 CNC Lathe reports an alarm or asks for chuck torque spec during retooling.

1. **Trigger:** The supervisor notices an operator paused at machine CNC-05.
2. **Access:** The supervisor pulls out their smartphone, connected to the plant's internal Wi-Fi, and opens the Shop Floor Copilot web app.
3. **Query:** They tap the quick chip or type: *"What is the chuck mounting bolt torque?"*
4. **Result:** The Copilot instantly returns: *"110 Nm in a criss-cross sequence using a calibrated torque wrench"* along with the exact citation: `MNT-MAN-CNC-02.pdf, Page 1`.
5. **Action:** The supervisor verifies the wrench setting with the operator and signs off on the restart.
6. **What Could Go Wrong:**
   - App hallucinates a generic torque value not specific to the TX-200 model.
   - Network dead-zones on the factory floor block cloud access.
   - The app cites an obsolete procedure version.
   - Small text is illegible from arm's length in dim plant lighting.

---

## 3. AI Challenge (Critique & Reflection)

I simulated a critique by prompting an AI playing the role of a skeptical Manufacturing Plant Manager and Enterprise Product Manager.

### Key Points of Conversation:
* **Critique 1:** *"Factory floors are dirty and supervisors wear PPE gloves. Nobody wants to type paragraphs of text into a tiny phone box while alarms are blaring."*
* **Critique 2:** *"If your app retrieves answers from old revision files (like QC-SOP-014 Rev 03 instead of Rev 04), you will cause non-conforming parts to be shipped."*
* **Critique 3:** *"What prevents the model from guessing when an SOP doesn't cover the question? A guess in manufacturing leads to equipment damage or safety violations."*

### Reflection:
* **What I Agreed With:**
  - The supervisor needs **high-contrast UI**, **one-tap quick action chips**, and **concise, bulleted answers** with bold values (torques, pressures).
  - A strict negative constraint is mandatory: the system must refuse to answer if the context does not contain the information.
  - Document versioning matters: system instructions must enforce using the latest revision (Rev 04 over Rev 03).
* **What I Disagreed With:**
  - The critique suggested full voice conversation. In a real machine shop with 80+ dB noise from compressors and CNC spindles, speech-to-text accuracy degrades significantly. Mobile quick-tap chips and short search queries are far more dependable.
* **Changes Made:**
  - Implemented one-tap quick prompt chips for common shift questions.
  - Built a fallback mechanism that shows a clear amber `"NOT FOUND IN DOCS"` badge with zero citations whenever a query is outside the plant manuals.

---

## 4. The Improvement Added & Why

### Added Feature: Mobile-Optimized Action Card with Direct Source Verification & Quick-Action Chips
* **Why:** Shop-floor supervisors need verification in under 5 seconds. Standard chatbots return conversational essays that require pinching and zooming.
* **Details:**
  1. **Quick-Action Chips:** One-tap triggers for high-frequency topics (LOTO, Coolant, Alarms).
  2. **High-Contrast Verification Badge:** Clearly tags the answer as `VERIFIED SOP` (green) or `NOT FOUND IN DOCS` (amber).
  3. **Page-Exact Snippet Cards:** Supervisors can visually confirm the exact excerpt and page number without needing to download or browse the full PDF.

---

## 5. Final Reflection

### What I'd Build Next
1. **QR Code Machine Scanner:** Scanning a QR tag on CNC-04 would auto-filter retrieval to only `MNT-MAN-CNC-02` without typing machine names.
2. **Offline PWA (Progressive Web App):** Cache key emergency procedures (like Lockout/Tagout SAF-SOP-003) locally in browser storage for zero-connectivity dead spots.
3. **Multi-Modal Schematic Viewer:** Ability to zoom into PDF engineering diagrams and CMM dimension schematics directly in the card.

### What I'm Unsure About
* How plant network security handles supervisor devices (strict intranet firewalls, MDM profiles, or BYOD policies).
* How many concurrent supervisors the local Ollama instance on single edge hardware can handle simultaneously during shift changes.

### Questions I'd Ask the Customer
1. What are the top 10 most frequent alarms or SOP lookups supervisors perform during a shift?
2. Do supervisors carry company-managed rugged devices (e.g., Zebra/Honeywell) or personal smartphones?
3. How are engineering changes and SOP revisions distributed and audited across the plant floor?

### Biggest Challenge & How It Was Handled
* **Challenge:** Ensuring the local LLM strictly cited the updated revision (`QC-SOP-014 Rev 04`) rather than the older `Rev 03` when both documents existed in the knowledge base, while preventing hallucinations on out-of-domain questions.
* **Resolution:** Engineered a multi-chunk context prompt with explicit system instructions to prioritize higher revision numbers, combined with a strict rejection fallback trigger that suppresses source citations whenever the model indicates missing documentation.