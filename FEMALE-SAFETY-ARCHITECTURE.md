# SURAKSHA NETRA — FEMALE SAFETY & THREAT DETECTION ARCHITECTURE

**System Version:** SURAKSHA NETRA 1.0.0 (Production Candidate)  
**Document Revision:** 1.0.0  
**Classification:** Restricted Public Safety & Defense Architecture  
**Hardware Target:** AMD Ryzen 5 7600X (6 Physical Cores, 12 Threads), 16 GB DDR5 RAM, Pure CPU Runtime (`torch==2.15.0+cpu`)  

---

## 1. Primary Mission Statement

Female safety is the **PRIMARY OBJECTIVE** of the SURAKSHA NETRA surveillance platform. Traditional CCTV surveillance systems treat public safety as generic motion or fight detection, resulting in high false-positive rates for normal social interactions (e.g., handshakes, greetings, crowded transit) while missing subtle, predatory behaviors such as coercive cornering, persistent pursuit, stalking, and non-consensual physical restraint.

The **SURAKSHA NETRA Female Safety Threat Detection Subsystem** is an integrated multi-modal AI engine that monitors public, commercial, and transit spaces to detect potential sexual violence, harassment, and coercive physical encounters in real time, while enforcing strict privacy-preserving principles and mandatory human-in-the-loop verification.

---

## 2. 12 Behavioral Classification Classes

The subsystem models 12 distinct physical and behavioral interaction patterns:

| ID | Class Enum | Description | Severity Level | Verification Gate |
| :---: | :--- | :--- | :---: | :---: |
| **0** | `NORMAL_ACTIVITY` | Routine public movement, solitary standing, walking, distant pedestrians, consensual greeting (handshake, embrace). | **LOW** | Automated (MONITOR) |
| **1** | `UNWANTED_INTERACTION` | Non-reciprocal approach, intrusive social distance violation (< 1.2 m), loitering in proximity to lone female. | **MEDIUM** | Automated (LOG) |
| **2** | `HARASSMENT_RISK` | Prolonged following across consecutive frames (> 3 s), shadowing, repeated direction changes matching target. | **MEDIUM** | Automated (LOG) |
| **3** | `COERCIVE_BEHAVIOUR` | Intrusive reach into personal space, persistent positioning in target's path, intimidating posture. | **HIGH** | Human Operator Review |
| **4** | `FORCED_RESTRAINT` | Physical wrist-to-wrist grabbing, arm pinning, or clothing clutching accompanied by defensive posture change. | **CRITICAL** | Rapid Human Verification + Dispatch |
| **5** | `FORCED_DRAGGING` | Coupled motion displacement while in close physical contact with target body tilt or ground collapse. | **CRITICAL** | Rapid Human Verification + Dispatch |
| **6** | `BLOCKED_ESCAPE` | Active path obstruction, cornering against architectural boundaries (walls, corridors, exits). | **HIGH** | Human Operator Review |
| **7** | `PURSUIT` | High velocity directional alignment, rapid distance closure, speed differential (> 1.2x target velocity). | **HIGH** | Human Operator Review |
| **8** | `GROUP_INTIMIDATION` | Multiple individuals (>= 3) forming angular encirclement (> 65% coverage) around single target. | **HIGH** | Human Operator Review |
| **9** | `PHYSICAL_ASSAULT` | High-energy kinetic impact, violent optical flow bursts in interaction zone, striking or shoving. | **CRITICAL** | Rapid Human Verification + Dispatch |
| **10** | `POSSIBLE_SEXUAL_VIOLENCE` | Severe physical aggression, violent ground pinning (target tilt >= 70°), prolonged ground-level struggle. | **CRITICAL** | Rapid Human Verification + Dispatch |
| **11** | `UNCERTAIN_ACTIVITY` | Sensor noise, extreme optical occlusion, camera shake, ambiguous interactions requiring observation. | **LOW** | Automated (MONITOR) |

---

## 3. High-Level Subsystem Architecture

```mermaid
flowchart TD
    FrameInput["RTSP / Video Stream (1080p/720p)"] --> YOLO["YOLOv8n Person Detector (CPU)"]
    YOLO --> BBoxes["Person Bounding Boxes & Confidence"]
    BBoxes --> ByteTrack["ByteTracker (Kalman Filter 8D, 2-Stage Association)"]
    ByteTrack --> Tracks["Tracked Person Entities (Stable IDs)"]
    
    Tracks --> Pose["YOLOv8n-Pose (17 COCO Keypoints)"]
    Pose --> Keypoints["Skeletons, Angles & Limb Vectors"]
    
    FrameInput --> VideoMAE["VideoMAE / Optical Flow Buffer (16 Frames)"]
    VideoMAE --> ActionFeats["Temporal Action & Kinetic Energy"]
    
    Tracks --> FeatExt["Interaction Feature Extractor (backend/female_safety.py)"]
    Keypoints --> FeatExt
    ActionFeats --> FeatExt
    
    FeatExt --> Vec["12-D Spatial-Kinematic Vector + 75-D VideoMAE Pool"]
    
    Vec --> XGB["XGBoost Champion Classifier (SURAKSHA-FEMALE-SAFETY-1.0)"]
    Vec --> Rules["Deterministic Anti-False-Alert Rule Engine"]
    
    XGB --> Arbiter["Graduated Alert Arbiter"]
    Rules --> Arbiter
    
    Arbiter --> Res["FemaleSafetyResult (Category, AlertLevel, Reasons)"]
    Res --> RiskEngine["Central RiskEngine (risk_engine.py)"]
    RiskEngine --> WebSocket["WebSocket Hub (ws_hub.py)"]
    WebSocket --> UI["Next.js Live Dashboard (CCTV Viewport & Badges)"]
```

---

## 4. Multi-Modal Feature Extraction Pipeline

The feature extractor (`FemaleSafetyAnalyzer.extract_features`) evaluates spatial, kinetic, and biomechanical parameters from tracking and pose streams:

### 4.1. Spatial & Proximity Geometry
1. **Normalized Interpersonal Distance ($d_{norm}$):**
   $$d_{norm} = \frac{\sqrt{(c_{x1} - c_{x2})^2 + (c_{y1} - c_{y2})^2}}{\sqrt{W^2 + H^2}}$$
   Distances are normalized by the frame diagonal to ensure scale invariance across 1080p, 720p, and VGA streams.
2. **Rate of Distance Closure (Approach Velocity):**
   First derivative of interpersonal distance over sliding time windows:
   $$v_{approach} = \max\left(0, \frac{d_{t-1} - d_t}{\Delta t}\right)$$
3. **Escape Impedance & Path Obstruction:**
   Evaluates whether the instigator's location lies directly along the projected velocity vector of the target:
   $$\text{Obstruction} = \frac{\mathbf{v}_{target} \cdot (\mathbf{c}_{instigator} - \mathbf{c}_{target})}{\|\mathbf{v}_{target}\| \|\mathbf{c}_{instigator} - \mathbf{c}_{target}\|}$$

### 4.2. Trajectory Dynamics & Pursuit Vectors
4. **Velocity Directional Alignment:**
   Cosine similarity of displacement vectors between consecutive frames:
   $$\cos(\theta) = \frac{\mathbf{v}_1 \cdot \mathbf{v}_2}{\|\mathbf{v}_1\| \|\mathbf{v}_2\|}$$
   Values $\approx 1.0$ indicate correlated trajectory heading (stalking / pursuit).
5. **Speed Ratio:**
   $$\text{Ratio} = \frac{\|\mathbf{v}_{instigator}\|}{\|\mathbf{v}_{target}\| + \epsilon}$$
   Ratios $> 1.20$ combined with closing distance trigger `PURSUIT` alerts.

### 4.3. Biomechanical & Limb Interaction Features
6. **Arm Extension & Reaching Vectors:**
   Vectors from instigator's shoulders to wrists directed toward target's torso centroid.
7. **Wrist-to-Wrist Proximity (Physical Restraint):**
   Minimum pairwise distance between left/right wrists of person 1 and person 2:
   $$d_{wrist} = \min_{i \in \{L, R\}, j \in \{L, R\}} \|\mathbf{w}_{1,i} - \mathbf{w}_{2,j}\|$$
8. **Body Tilt & Ground Pinning:**
   Torso inclination from vertical ($0^\circ = \text{upright}, 90^\circ = \text{horizontal}$). Tilt $\ge 70^\circ$ within intimate proximity flags ground pinning (`POSSIBLE_SEXUAL_VIOLENCE`).
9. **Coupled Displacement (Dragging):**
   Sustained simultaneous velocity vector ($> 4.0\text{ px/frame}$) while in close physical contact with target posture tilt $\ge 25^\circ$.
10. **Group Encirclement Coverage:**
    Angular distribution of surrounding individuals relative to target centroid using circular sector analysis. Angular coverage $> 65\%$ flags `GROUP_INTIMIDATION`.

---

## 5. False Alert Suppression Engine

To prevent false alarms in crowded or friendly public spaces, the engine enforces deterministic suppression gates:
- **Consensual Handshake Gate:** Symmetric upright posture (tilt $< 20^\circ$), mutual hands meeting in central space without torso grasping, low motion energy. Evaluates to `NORMAL_ACTIVITY` (LOW).
- **Consensual Embrace / Hug Gate:** Upright torso alignment, symmetric close contact, absence of rapid struggling motion or ground collapse. Evaluates to `NORMAL_ACTIVITY` (LOW).
- **Crowded Public Spacing:** Independent trajectory vectors with non-convergent headings in transit stations and sidewalks.
- **Single-Person Cap:** Optical flow bursts or rapid movements by an isolated individual cannot trigger violence or sexual violence alerts.

---

## 6. Privacy & Anti-Bias Architecture

1. **Zero Biometric Identification:** The subsystem operates strictly on anonymous bounding boxes and 17-point COCO wireframe skeletons. No facial recognition, facial landmarking, skin-tone analysis, or demographic profiling is implemented or permitted.
2. **Demographic Agnosticism:** Spatial proximity, pursuit vectors, and restraint geometries apply uniformly across all individuals.
3. **Edge Processing Compliance:** In-memory frame processing with zero external cloud transmission. Snapshots are stored locally with AES-256 encrypted access.
4. **Human-in-the-Loop Safeguard:** Automated emergency dispatch is strictly prohibited without human operator verification on HIGH and CRITICAL alerts.
