#  Restaurant CCTV Analytics Pipeline

A production-grade, computer vision-based analytics engine designed to transform raw CCTV streams from restaurant environments into actionable operational metrics. The system tracks customer occupancy, evaluates table cleanliness cycle durations, monitors staff responsiveness (order taking), and logs food serving events.

---

##  Core System Architecture & Workflow

The pipeline runs sequentially on each incoming video frame. The core flow is designed to maximize precision by nesting deep learning inferences inside localized crops:

```mermaid
graph TD
    A[Raw Video Frame] --> B[Person Tracker: YOLOv8 + BoT-SORT]
    B --> C[Active Person Bboxes]
    
    C --> D{Is Person a Waiter?}
    
    D -->|Zero-Shot Uniform Check| E[Waiter Role Confirmed]
    D -->|Cosine Similarity matching| E
    
    E --> F[MediaPipe Pose & Hand Landmark Extraction]
    F --> G[Activity Detector]
    
    G -->|Hands Close < 0.18 for 3s| H[ORDER TAKEN]
    G -->|Wrist HSV Plate Detection| I[FOOD SERVING DETECTED]
    
    I --> J[Compute distance between Hand and Table Centroids]
    J -->|Find Closest Table < 400px| K[FOOD SERVED at Table ID]
    
    C -->|If Customer| L[Zero-Shot Session Stitching]
    L -->|ResNet50 Embedding Re-ID| M[Active Customer Session]
    
    M --> N[Table Occupancy Engine]
    K --> O[Update Table State History]
    H --> O
    N --> O
    
    O --> P[SQL Databases & Live Visual Overlay]
```

---

##  Project Directory Layout

```
wgtech/
├── analytics/
│   ├── cleanliness/
│   │   ├── cleanliness_engine.py  # Tracks table vacant/occupied/dirty/clean state cycles
│   │   └── plate_detector.py      # Infers dirtiness from dishware presence metrics
│   ├── config/
│   │   └── tables.json            # Table ROI definitions (polygons and center points)
│   ├── database/
│   │   ├── database_manager.py    # Main ORM manager coordinating core metrics database
│   │   ├── db.py                  # SQLAlchemy engine and local session initialization
│   │   ├── models.py              # Declarative DB models (sessions, occupancy, service metrics)
│   │   └── serving_event_logger.py# High-performance event logger for food serving events
│   ├── occupancy/
│   │   └── occupancy_engine.py    # Manages customer spatial presence and waiter assignments
│   ├── roi/
│   │   ├── table_manager.py       # Manages table ROIs (ArUco calibration, manual tool, dwell learning)
│   │   ├── auto_roi.py            # Learns table coordinates dynamically from customer clustering
│   │   ├── dwell_cluster.py       # DBScan-based clustering algorithm for customer dwell hot spots
│   │   └── roi_tool.py            # Interactive manual annotation tool for defining table polygons
│   ├── tracking/
│   │   ├── osnet.py               # Feature extractor (ResNet50 backboned deep model)
│   │   ├── person_tracker.py      # Orchestrates YOLOv8 detection and BoT-SORT tracking
│   │   ├── serving_detector.py    # MediaPipe Hand & Pose analysis + white/black plate HSV checks
│   │   └── session_manager.py     # Tracks zero-shot customer Re-ID & temporary absences
│   ├── visualization/
│   │   └── renderer.py            # HUD dashboards, status cards, and table overlays
│   └── pipeline.py                # Main executable running the sequential pipeline loop
├── diner.mp4                      # Video asset
├── requirements.txt               # Dependencies listing
├── restaurant_analytics.db        # Core metrics database (SQLite)
├── serving_logs.db                # Food serving event logs (SQLite)
└── waiter_logs.db                 # Waiter order-taking event logs (SQLite)
```

## 🔬 Subsystems & Methodologies Detailed

The pipeline consists of several interconnected modules. Below is a detailed breakdown of the functionality, methodology, and primary files involved in each subsystem:

### 1. Person Detection & Tracking
* **Functionality**: Locates all humans in each frame and tracks their individual movement paths over time, maintaining consistent IDs across frames.
* **Methodology**: 
  - **YOLOv8**: A pre-trained YOLOv8 object detector isolates the `person` class (`class_id = 0`) to locate candidates.
  - **BoT-SORT**: Integrates Kalman filtering (motion projection), spatial intersection-over-union (IoU), and camera motion compensation to link bounding boxes across frames.
* **Key File**: [person_tracker.py](file:///Users/gaurisudharsinip/Desktop/wgtech/analytics/tracking/person_tracker.py)

### 2. Staff (Waiter) Classification
* **Functionality**: Classifies tracked persons as either "waiter" or "customer" without needing a custom-trained model.
* **Methodology**: 
  - **Deep Feature Embedding & Cosine Similarity**: Extracts a 2048-dimensional feature vector of the upper 40% of the person's bounding box using a ResNet-based OSNet. This embedding is evaluated against template staff uniform vectors using Cosine Similarity.
  - **HSV Color Heuristics**: Slices the central 50% width of the crop (excluding background) and computes:
    - **Shirt (Upper crop)**: Values matching high brightness (`Value > 175`) and low saturation (`Saturation < 65`).
    - **Pants (Lower crop)**: Values matching dark clothing (`Value < 85`).
  - **Pixel-Ratio Thresholding**: Requires $\ge 20\%$ of the upper body to match the white shirt, and $\ge 40\%$ of the lower body to match the dark pants, making it highly robust under shadow variations.
* **Key File**: [person_tracker.py](file:///Users/gaurisudharsinip/Desktop/wgtech/analytics/tracking/person_tracker.py)

### 3. Customer Re-Identification (Re-ID)
* **Functionality**: Stitches customer session IDs back together when tracking breaks (e.g., if a customer is temporarily occluded by a passing waiter or stands up and sits back down).
* **Methodology**: 
  - **Embedding Memory**: Saves deep ResNet50 visual embeddings for lost customers.
  - **Zero-Shot Matching**: When a new track ID appears, the `SessionManager` computes its cosine similarity against the database of lost track embeddings. If a match exceeds the similarity threshold and falls within a 300-second grace window, the new track is matched to the existing customer session, resuming their metrics smoothly.
* **Key File**: [session_manager.py](file:///Users/gaurisudharsinip/Desktop/wgtech/analytics/tracking/session_manager.py)

### 4. Waiter Action Detection (Order Taking & Food Serving)
* **Functionality**: Recognizes operational waiter tasks (writing orders or carrying/serving food plates).
* **Methodology**: Crops the isolated waiter bounding box (adding 20px padding) to run localized MediaPipe estimators:
  - **Order Taking (Writing)**: Computes the 3D distance between left and right wrist joint coordinates. If they are held close together (`distance < 0.18`) for a continuous duration of $\ge$ 3.0 seconds, it signifies writing.
  - **Food Serving (Plates)**: Detects when the wrist joints are elevated (wrist above elbows or shoulders) and segments a 45px crop around the wrist using HSV. It checks for a minimum threshold (15%) of white pixels (white plate/tray) or black pixels (black dishware).
* **Key File**: [serving_detector.py](file:///Users/gaurisudharsinip/Desktop/wgtech/analytics/tracking/serving_detector.py)

### 5. Centroid-Based Serving Attribution
* **Functionality**: Assigns food serving events to the correct table by tracking the waiter's hand coordinates.
* **Methodology**: When a serving action is detected, the pipeline obtains the specific frame coordinates of the serving hand/wrist. It calculates the Euclidean distance between this coordinate and the centroids (`center`) of all table polygons. The closest table centroid within a 400px threshold is flagged as served and logged.
* **Key File**: [pipeline.py](file:///Users/gaurisudharsinip/Desktop/wgtech/analytics/pipeline.py)

### 6. Table Occupancy Engine
* **Functionality**: Tracks customer seatings, registers waiter presence, and logs table metrics (e.g. waiter response time).
* **Methodology**:
  - **Polygon Containment**: Uses OpenCV's 2D geometry mapping (`cv2.pointPolygonTest`) checking if the bottom-center anchor of a person's bounding box is inside or within 180px of a table polygon.
  - **Occupancy Delay**: Enforces a temporary validation delay before changing state to prevent brief passers-by from falsifying occupancy data.
  - **Locking Check**: Occupancy status remains locked as long as a database customer session is active, even if tracking temporarily drops.
* **Key File**: [occupancy_engine.py](file:///Users/gaurisudharsinip/Desktop/wgtech/analytics/occupancy/occupancy_engine.py)

### 7. Cleanliness Cycle Analytics
* **Functionality**: Monitors table status transitions (`CLEAN` -> `OCCUPIED` -> `TEMPORARY_ABSENCE` -> `DIRTY` -> `CLEAN`) and records clear time metrics.
* **Methodology**:
  - **Zero-Shot Plate Detection**: When a table is vacated, a ResNet50 model crops the table polygon and checks if the predicted ImageNet classes match tableware (such as *dining table, plate, cup, bowl, soup bowl*). If tableware count metrics match, it marks the table as `DIRTY`.
  - **Dishes Cleared**: Once table crops return clean signals, the system transitions the table back to `CLEAN` and logs the service duration.
* **Key Files**: [cleanliness_engine.py](file:///Users/gaurisudharsinip/Desktop/wgtech/analytics/cleanliness/cleanliness_engine.py) and [plate_detector.py](file:///Users/gaurisudharsinip/Desktop/wgtech/analytics/cleanliness/plate_detector.py)

### 8. Database Manager
* **Functionality**: Maintains system logs across three SQLite databases (`restaurant_analytics.db`, `waiter_logs.db`, and `serving_logs.db`).
* **Methodology**: Logs customer session timelines, occupancy timelines, cleanliness durations, and service metrics via SQLAlchemy models to compile daily summaries.
* **Key File**: [database_manager.py](file:///Users/gaurisudharsinip/Desktop/wgtech/analytics/database/database_manager.py)

---

##  Database Schemas & Logs

The system maintains three databases for storage segregation:

### 1. `restaurant_analytics.db` (Operational Statistics)
* **`customer_sessions`**: Tracks total seatings, entry/exit timestamps, and waiter engagement response times.
* **`occupancy_logs`**: Time-series log of active customers and waiters per table.
* **`table_state_history`**: Tracks cleanliness status transition durations (e.g. how long a table remains `DIRTY` before being cleared).
* **`waiter_service_metrics`**: High-level staff response times from customer arrival to first engagement.
* **`daily_summary`**: Aggregate daily KPIs (average dining durations, turnover, peak occupancy).

### 2. `waiter_logs.db` (Order Taking)
* Logs the event when a waiter spends $\ge$ 3 seconds taking an order:
  - `waiter_id`, `table_id`, `timestamp`, `log_type` ("order taken").

### 3. `serving_logs.db` (Food Serving)
* High-performance log registering serving timestamps:
  - `waiter_id`, `table_id`, `food_type` (e.g., plate, bowl, black plate), `timestamp`, `frame_number`, `confidence`.

---

##  Live Visualization HUD

The HUD renders clean dashboard elements directly on the frames:
* **Table Polygons**: Transparent overlays indicating table status (`CLEAN` = green, `DIRTY` = red, `OCCUPIED` = blue).
* **Occupancy Timer**: Flashes a red card detailing exactly how long the table has been occupied.
* **ORDER TAKEN Banner**: Flashes yellow at 2Hz directly on the table when a notepad writing action is logged.
* **FOOD SERVED Banner**: Flashes in bright orange `(0, 120, 255)` with a white border at 2Hz for 10 seconds post-serving.

---

##  Setup & Execution

### 1. Installation
Set up a python environment (Python 3.10+ recommended):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install mediapipe
```

### 2. Running the Pipeline
Run the engine on your raw CCTV footage:
```bash
# Process video slice from 1500s to 1600s
python3 analytics/pipeline.py --video diner.mp4 --start 1500 --end 1600
```

### 3. Verification & Testing
Execute the test suites to verify tracking, database, and serving detector components:
```bash
.venv/bin/python3 scratch/test_serving_detector.py
.venv/bin/python3 scratch/test_cleanliness_locking.py
.venv/bin/python3 scratch/test_black_plate.py
```
