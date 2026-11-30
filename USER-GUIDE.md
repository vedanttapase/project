# SURAKSHA NETRA — OPERATOR & USER MANUAL

**System Version:** SURAKSHA NETRA 1.0.0 (Production Candidate)  
**Target Audience:** Security Officers, Tactical Operators, Facility Administrators  
**Date:** 2026-11-16

---

## 1. System Mission & Operational Doctrine

**SURAKSHA NETRA** (*"Security Eye"*) is a sovereign AI-driven tactical surveillance and threat triage platform. The platform autonomously analyzes real-time video feeds from public, urban, and perimeter CCTV cameras to detect:
1. Physical violence, fighting, and unauthorized perimeter intrusion.
2. Slip-and-fall emergencies and sudden biomechanical collapses.
3. **Female safety threats:** Unwanted physical contact, coercive stalking, forced wrist restraint, forced dragging, and group encirclement.

> [!IMPORTANT]
> **Core Doctrine: Mandatory Human Verification**  
> SURAKSHA NETRA operates under an **Operator-in-the-Loop** doctrine. Visual algorithms identify visual patterns and kinematic anomalies, but **cannot establish legal consent, psychological intent, or criminal liability**. All `HIGH` and `CRITICAL` alerts require explicit human operator confirmation before emergency dispatch or external siren escalation.

---

## 2. Accessing the Dashboard & Authentication

1. Open a modern web browser (Google Chrome, Microsoft Edge, or Firefox) and navigate to:  
   **`http://localhost:3000`** (or your designated server IP).
2. Enter your authorized operator credentials:
   - **Username:** `admin` (or assigned officer handle)
   - **Password:** Provided by system administrator
3. Upon authentication, you will be redirected to the **National Defense Command Dashboard**.

---

## 3. Navigating the Command Dashboard

The Command Dashboard provides a unified single-pane-of-glass interface organized into tactical zones:

### 3.1 KPI Status Header
- **Streaming Cameras:** Count of operational video streams transmitting live frames.
- **Active Detections Today:** Cumulative computer vision detections processed across all feeds.
- **Open Alerts Triage:** Real-time count of alerts categorized into **Fresh Live Threats** vs **Historical Ledger Backlog**.
- **System Health Index:** Edge inference telemetry and model readiness status (nominal: 100%).

### 3.2 Primary CCTV Surveillance Viewport
- **Camera Selector:** Switch between registered cameras (`CAM-01 Main Perimeter`, `CAM-02 Transit Concourse`, etc.) using the top-right dropdown.
- **Live Video Display:** Stream rendered with sub-second latency, displaying color-coded bounding boxes and track IDs.
- **HUD Telemetry Bar:** Displays real-time operational status for all 7 active AI engines:
  - `YOLOv8 (Ready)`: Neural person detection.
  - `ByteTrack (Active)`: Kalman multi-target tracking.
  - `YOLO-Pose (Enabled)`: 17-joint COCO posture estimation.
  - `VideoMAE (Transformer Active)`: Kinetics temporal action classification.
  - `XGBoost (Loaded)`: 9-D kinematic risk scoring.
  - `Female Safety (Active)`: 15-D spatiotemporal behavioral threat analysis.
- **Snapshot Evidence Button:** Click the camera icon in the lower viewport toolbar to capture an instant evidence dossier with bounding box coordinates.

---

## 4. Female Safety & Behavioral Threat Matrix

Located prominently below the primary viewport, this dedicated module provides real-time situational awareness for safeguarding women in surveillance zones:

```
+---------------------------------------------------------------------------------------+
|  FEMALE SAFETY & BEHAVIORAL THREAT MATRIX                     GRADUATED: [CRITICAL]   |
|---------------------------------------------------------------------------------------|
|  [ Observable Risk Indicator ]        [ Model Explainability & Behavioral Factors ]   |
|  FORCED_RESTRAINT                     #1 Wrist-to-wrist proximity (0.84) coupled with  |
|  [CRITICAL RISK]  Conf: 91.0%            target posture tilt (42.0°).                 |
|  [!] MANDATORY HUMAN VERIFICATION     #2 Target body displacement under restraint.    |
|---------------------------------------------------------------------------------------|
|  Distance: 0.040 | Arm Reach: 0.82 | Wrist Prox: 0.78 | Tilt: 42.0° | Count: 2 Persons|
+---------------------------------------------------------------------------------------+
```

### 4.1 Threat Categories & Graduated Alert Levels
- **`LOW` (Routine Surveillance):**
  - `NORMAL_ACTIVITY`: Individuals maintain standard interpersonal distance (>25% frame) with upright posture.
- **`MEDIUM` (Observation Recommended):**
  - `UNWANTED_INTERACTION`: Intrusive close approach (<12% frame) with non-consensual reach indicators.
  - `HARASSMENT_RISK`: Repeated spatial encroachment persisting over multiple frame windows.
- **`HIGH` (Immediate Operator Attention):**
  - `GROUP_INTIMIDATION`: 3 or more individuals encircling a central target (>65% angular coverage).
  - `COERCIVE_BEHAVIOUR`: Arm reaching within intimate boundary (<8% frame) with target retreat hesitation.
  - `PURSUIT`: Directionally aligned chase with matched acceleration.
- **`CRITICAL` (Emergency Triage Escalation):**
  - `FORCED_RESTRAINT`: High wrist-to-wrist proximity coupled with target posture tilt (pulling / holding).
  - `FORCED_DRAGGING`: Physical displacement while in coupled contact with target tilt >45°.
  - `PHYSICAL_ASSAULT`: Violent strikes, kicking, or rapid knockdown.

### 4.2 Understanding Explainability Reasons
Each detection surfaces human-readable justifications explaining **why** the AI flagged the interaction. These factors allow operators to immediately understand the physical dynamics without guessing what the neural network observed.

---

## 5. Operator Alert Triage Protocol

When an alert is registered in the **Alert Triage & Incident Ledger**, follow the standard three-step operating procedure:

1. **Review Alert Details:** Click on the alert row to open the **Evidence Dossier**. Inspect the frozen video frame, camera source, timestamp, and explainability factors.
2. **Assess Situation:**
   - If the alert is `HIGH` or `CRITICAL`, observe whether physical distress or restraint is present.
3. **Execute Operator Decision:**
   - **`Acknowledge`:** Marks the alert as actively being investigated, pausing repeat notifications.
   - **`Verify Threat & Escalate`:** Confirms a genuine security incident. Logs officer identity in the immutable audit trail and unlocks tactical response dispatch.
   - **`False Alarm`:** Dismisses benign social interactions (e.g., friendly handshake, friends walking together, crowded transit queue) with a mandatory audit record.

---

## 6. Audit Trail & Evidentiary Export

1. Navigate to **System Telemetry & Audit Logs** from the sidebar (`/logs`).
2. Filter logs by severity (`INFO`, `WARN`, `AUDIT`, `ERROR`) or component (`DETECTOR`, `RISK_ENGINE`, `AUTH`).
3. Click **Export Audit JSON** to download a cryptographically dated JSON file (`suraksha_audit_logs_<timestamp>.json`) for official legal and court documentation.
