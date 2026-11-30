# SURAKSHA NETRA — GRADUATED ALERT LOGIC & ETHICAL SURVEILLANCE SPECIFICATION

**System Version:** SURAKSHA NETRA 1.0.0 (Production Candidate)  
**Document Revision:** 1.0.0  
**Classification:** Operational Security & Human-Machine Teaming Protocol  
**Domain:** Female Safety Threat Detection Subsystem  

---

## 1. Architectural Philosophy: Graduated Alert Levels

A major vulnerability in automated surveillance is binary alarm triggering ("alarm" vs. "no alarm"), which leads to operator fatigue, excessive false dispatches, and eventual disregard of system warnings.

SURAKSHA NETRA implements a **Graduated Multi-Tier Alert Framework** that maps behavioral classifications to proportional operational actions. Every threat evaluation is accompanied by explicit mathematical explainability factors, sensor corroboration confidence, and strict escalation gates.

```mermaid
stateDiagram-v2
    [*] --> LOW
    LOW --> MEDIUM: Non-reciprocal approach / following > 3s
    MEDIUM --> HIGH: Cornering / Encirclement / Arm reach
    HIGH --> CRITICAL: Wrist restraint / Dragging / Ground pinning
    CRITICAL --> HIGH: Target escapes / Struggle terminates
    HIGH --> MEDIUM: Instigator retreats / Spacing restored
    MEDIUM --> LOW: Routine activity resumed (> 5s)
    
    note right of LOW
      Action: MONITOR
      Operator: Passive
      Verification: None
    end note
    
    note right of MEDIUM
      Action: LOG
      Operator: Viewport highlight
      Verification: None
    end note
    
    note right of HIGH
      Action: SEND_ALERT
      Operator: Audio ping + banner
      Verification: Human Review Req.
    end note
    
    note right of CRITICAL
      Action: ESCALATE
      Operator: Modal override + rapid dispatch
      Verification: Mandatory Human Gate
    end note
```

---

## 2. Graduated Tier Specification

### Tier 1: LOW (Action: `MONITOR`)
- **Applicable Classes:** `NORMAL_ACTIVITY`, `UNCERTAIN_ACTIVITY`
- **Operational Meaning:** Standard baseline surveillance. Individuals are engaged in typical public behaviors (walking, standing, solitary waiting, transit transit, consensual greetings).
- **Trigger Conditions:**
  - Solitary individual in frame.
  - Interpersonal distance $> 25\%$ of normalized frame diagonal ($> 2.5\text{ m}$).
  - Consensual handshake (upright posture, mutual wrist contact without torso grasping).
  - Consensual hug / embrace (symmetric proximity, upright posture, no struggling motion).
- **System Action:** Silently log telemetry; update occupancy counters; no notification sound or operator banner.

### Tier 2: MEDIUM (Action: `LOG`)
- **Applicable Classes:** `UNWANTED_INTERACTION`, `HARASSMENT_RISK`
- **Operational Meaning:** An interaction requires logging and soft visual tracking due to non-standard spatial proximity or prolonged shadowing.
- **Trigger Conditions:**
  - Non-reciprocal approach closing interpersonal distance to $< 15\%$ frame diagonal without mutual greeting.
  - Directional alignment $\cos(\theta) > 0.65$ maintained across $\ge 3$ consecutive seconds (shadowing / persistent following).
  - Loitering in tight proximity to a lone female individual in isolated surveillance zones.
- **System Action:** Display yellow warning badge on camera viewport; log event entry with snapshot in SQLite database; camera bounding box turns amber.

### Tier 3: HIGH (Action: `SEND_ALERT`)
- **Applicable Classes:** `COERCIVE_BEHAVIOUR`, `BLOCKED_ESCAPE`, `PURSUIT`, `GROUP_INTIMIDATION`
- **Operational Meaning:** Pre-assault intimidation, coercive confinement, or active pursuit detected. An aggressive act is imminent or in progress.
- **Trigger Conditions:**
  - **Active Pursuit:** Directional alignment $\cos(\theta) > 0.70$, speed ratio $> 1.10$, distance closure velocity $> 0.05\text{ norm/s}$, sustained over $\ge 2$ frames.
  - **Blocked Escape / Cornering:** Target heading vector directly obstructed by instigator ($\text{Obstruction} > 0.65$) within intimate spacing ($< 12\%$ frame).
  - **Group Intimidation:** $\ge 3$ persons encircling target with angular coverage $> 65\%$.
  - **Intrusive Reach:** Arm reach score $> 0.60$ inside intimate spatial boundary ($< 8\%$ frame) with target defensive tilt.
- **System Action:** Audible alert tone at monitoring workstation; orange high-priority incident card rendered in live feed; operator is prompted to initiate active visual tracking; `human_verification_required = True`.

### Tier 4: CRITICAL (Action: `ESCALATE`)
- **Applicable Classes:** `FORCED_RESTRAINT`, `FORCED_DRAGGING`, `PHYSICAL_ASSAULT`, `POSSIBLE_SEXUAL_VIOLENCE`
- **Operational Meaning:** Severe, life-threatening violent altercation, non-consensual physical abduction, or sexual violence in progress.
- **Trigger Conditions:**
  - **Violent Ground Pinning:** Target posture tilt $\ge 70^\circ$ (collapsed/prone at ground level) while instigator maintains aggressive physical contact / reach.
  - **Forced Restraint:** Wrist-to-wrist proximity score $> 0.70$ combined with target posture tilt $> 35^\circ$.
  - **Forced Dragging:** Coupled displacement velocity $\ge 4\text{ px/frame}$ during intimate contact with target body tilt $> 25^\circ$.
  - **Physical Assault:** High kinetic optical flow ($> 0.70$) accompanied by violent arm reach and intimate spatial contact.
- **System Action:** Flashing red visual modal; high-urgency continuous alarm; pre-staged emergency dispatch ticket generated with GPS coordinates, camera ID, and evidence snapshot; `requires_human_verification = True`.

---

## 3. Multi-Frame Temporal Consistency Guardrail

Single-frame optical flow bursts, sudden camera movements, sensor noise, or passing shadows can generate transient computational spikes. To eliminate false critical alerts:

1. **Minimum Persistence Window:** A threat must persist for a minimum of 3 consecutive temporal frames before escalating to HIGH or CRITICAL alert status.
2. **Provisional Escalation Capping:** Any single-frame anomaly that lacks multi-frame persistence is capped at `HIGH` with an explicit reason tag:  
   `"Provisional escalation: single-frame anomaly capped at HIGH pending 3-frame temporal persistence."`
3. **Ground-Pinning Exception:** An immediate CRITICAL transition is permitted only when multi-joint pose estimation establishes unequivocal ground pinning (target tilt $\ge 70^\circ$, instigator contact $> 0.50$, confidence $> 0.90$).

---

## 4. Ethical, Legal, and Operational Boundaries

### 4.1. Observable Physical Behavior vs. Legal Intent
> [!IMPORTANT]
> Computer vision systems observe only physical photons, spatial boundaries, and kinematics. A CCTV camera **cannot infer internal subjective states, legal consent, or formal sexual intent**. 
> All system outputs are designated as *"Potential Behavioral Indicators"* or *"Observable Patterns"* rather than legal judgments.

### 4.2. Mandatory Human-in-the-Loop Safeguard
- Autonomous robotic intervention or automated law enforcement dispatch without human verification is **strictly prohibited**.
- The dashboard enforces an interactive operator confirmation toggle:
  - `CONFIRM THREAT` — Operator validates the visual altercation and dispatches rapid response.
  - `DISMISS FALSE POSITIVE` — Operator marks the event as a false alarm; the engine logs the incident features to the negative feedback loop.

### 4.3. Anti-Bias & Uniform Protection Safeguards
- The system evaluates purely geometric and kinematic relationships: interpersonal distance, velocity alignment, joint coordinates, and angular coverage.
- No demographic features (e.g., gender classification, racial categorization, age estimation, attire classification) are utilized in feature extraction or risk scoring.
- Thresholds are mathematically identical across all public surveillance locations.

### 4.4. Operator Operational Instructions
When an alert triggers, the monitoring station provides clear, non-judgmental guidance:
- **On HIGH Alert:** *"Verify camera feed immediately. Confirm whether individuals are acquainted or if evasive flight behavior is present. Prepare response team on standby."*
- **On CRITICAL Alert:** *"Immediate priority verification. Confirm physical struggle or ground pinning. Press Dispatch to transmit live coordinates and snapshot to campus/metro security patrol."*
