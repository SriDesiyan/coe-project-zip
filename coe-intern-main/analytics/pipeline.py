"""
Restaurant CCTV Analytics Pipeline — Main Orchestrator.

Wires together all modules:
    Video → PersonTracker → ROI Assignment → OccupancyEngine
                                           → CleanlinessEngine
          → Renderer → Output Video

"""
import sys
import argparse
import time
from pathlib import Path
import sqlite3
import datetime

import cv2
import numpy as np
import torch

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from roi.roi_config import load_tables, assign_to_table
from roi.table_manager import TableManager
from tracking.person_tracker import PersonTracker
from tracking.session_manager import SessionManager
from occupancy.occupancy_engine import OccupancyEngine
from cleanliness.cleanliness_engine import CleanlinessEngine
from cleanliness.plate_detector import PlateDetector
from visualization.renderer import Renderer
from database.database_manager import DatabaseManager
from database.serving_event_logger import ServingEventLogger
from tracking.serving_detector import detect_waiter_serving, HAND_MODEL_PATH, POSE_MODEL_PATH
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def init_waiter_db():
    db_path = project_root / "waiter_logs.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS waiter_visits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            waiter_id TEXT,
            table_id TEXT,
            timestamp REAL,
            log_type TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def log_waiter_visit_to_separate_db(waiter_id, table_id, timestamp):
    db_path = project_root / "waiter_logs.db"
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    created_at_str = datetime.datetime.utcnow().isoformat()
    cursor.execute("""
        INSERT INTO waiter_visits (waiter_id, table_id, timestamp, log_type, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, (str(waiter_id), str(table_id), float(timestamp), "order taken", created_at_str))
    conn.commit()
    conn.close()


def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


def parse_args():
    project = Path(__file__).parent.parent.resolve()
    parser = argparse.ArgumentParser(description="Restaurant CCTV Analytics Pipeline")
    parser.add_argument("--video", type=Path, default=project / "new.mp4")
    parser.add_argument("--out", type=Path, default=project / "inference_output" / "analytics_out.mp4")
    parser.add_argument("--tables", type=Path, default=Path(__file__).parent / "config" / "tables.json")
    parser.add_argument("--start", type=float, default=1500, help="Start time in seconds (default: 0)")
    parser.add_argument("--end", type=float, default=1600, help="End time in seconds (default: 120)")
    parser.add_argument("--conf", type=float, default=0.20, help="YOLO detection confidence")
    parser.add_argument("--calibrate", action="store_true",
                        help="Auto-detect tables from an empty-room frame. "
                             "Runs once at startup and saves to --tables path.")
    parser.add_argument("--calibrate-frame", type=int, default=0,
                        help="Frame number to use for auto-calibration (default: 0). "
                             "Choose a frame where the restaurant is empty.")
    parser.add_argument("--calibrate-method", type=str, default="aruco",
                        choices=["aruco", "yolo"],
                        help="Table calibration method: 'aruco' (default) or 'yolo'.")
    parser.add_argument("--aruco-dict", type=str, default="DICT_4X4_50",
                        help="ArUco dictionary (default: DICT_4X4_50).")
    parser.add_argument("--aruco-scale", type=float, default=5.0,
                        help="Scale factor for ArUco marker projection (default: 5.0).")
    parser.add_argument("--auto-roi", action="store_true",
                        help="Enable continuous dwell-clustering to discover and "
                             "refine table ROIs during the pipeline run.")
    parser.add_argument("--roi-refresh-interval", type=float, default=300.0,
                        help="Seconds between dwell-clustering refreshes (default: 300).")
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device()
    print(f"Device: {device}")

    # ── Table ROI Management ───────────────────────────────────
    # Use TableManager for dynamic table detection instead of
    # requiring a manually-created tables.json.
    table_mgr = TableManager(
        config_path=args.tables,
        video_path=args.video,
        calibrate_frame=getattr(args, "calibrate_frame", 0),
        enable_auto_detect=args.calibrate or not args.tables.exists(),
        enable_dwell_learning=args.auto_roi,
        refresh_interval_sec=args.roi_refresh_interval,
        calibrate_method=args.calibrate_method,
        aruco_dict=args.aruco_dict,
        aruco_scale=args.aruco_scale,
    )

    tables = table_mgr.get_tables()
    table_ids = table_mgr.get_table_ids()

    if not tables:
        print("[WARNING] No tables detected. The pipeline will run but "
              "occupancy/cleanliness analytics require at least one table.")
        print("  Options:")
        print("    1. Re-run with --calibrate using an empty-room frame")
        print("    2. Re-run with --auto-roi to learn tables from customers")
        print("    3. Manually create tables with:  python3 analytics/roi/roi_tool.py")
    else:
        print(f"Active table ROIs: {table_ids}")

    print("Initializing modules...")
    tracker = PersonTracker(device, conf=args.conf)
    session_manager = SessionManager(similarity_threshold=0.85, timeout_sec=900)
    occupancy = OccupancyEngine(table_ids, tables)
    cleanliness = CleanlinessEngine(table_ids)
    plate_detector = PlateDetector(device=device)
    renderer = Renderer(tables)

    db = DatabaseManager()
    db.initialize_db()
    init_waiter_db()
    
    # Initialize MediaPipe models
    hand_options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2
    )
    mp_hands = vision.HandLandmarker.create_from_options(hand_options)

    pose_options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        output_segmentation_masks=False
    )
    mp_pose = vision.PoseLandmarker.create_from_options(pose_options)
    
    # State tracking for database
    last_occ_log_time = 0
    active_db_sessions = {} # customer_track_id -> session_uuid
    lost_customer_timers = {} # customer_track_id -> time_lost
    previous_table_states = {} # table_id -> state
    table_waiter_first_seen = {} # table_id -> frame_time
    table_waiters_logged = {} # table_id -> set of logged waiter IDs
    table_waiter_absent_since = {} # (table_id, waiter_id) -> timestamp
    
    # Order taken tracking state
    waiter_order_writing_start = {}  # (table_id, waiter_id) -> start_frame_time
    order_taken_tables = {}          # table_id -> bool
    
    # Table occupancy locking state
    table_is_locked_occupied = {}    # table_id -> bool
    active_customer_tables = {}      # customer_track_id -> table_id
    table_occupied_start_time = {}   # table_id -> float
    
    # Food serving tracking state
    serving_logger = ServingEventLogger()
    waiter_last_serving_log_time = {}  # waiter_id -> timestamp
    food_served_tables = {}  # table_id -> frame_time when serving was detected

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {args.video}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = int(args.start * fps)
    end_frame = int(args.end * fps) if args.end > 0 else total_frames
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(args.out), fourcc, fps, (w, h))

    frame_num = start_frame
    print(f"Processing frames {start_frame}–{end_frame} "
          f"({args.start:.0f}s – {args.end:.0f}s)")
    print(f"\n{'='*60}")
    print("Starting Analytics Pipeline")
    print(f"{'='*60}\n")

    try:
        while frame_num < end_frame:
            t0 = time.time()
            ret, frame = cap.read()
            if not ret:
                break

            frame_time = frame_num / fps

            # ── Step 1: Track persons ──────────────────────────────
            persons = tracker.process_frame(frame, frame_time)

            # Run serving/writing pose detection for all tracked waiters
            for person in persons:
                if person.role == "waiter":
                    # Default flags
                    person.is_serving = False
                    person.is_order_taking = False
                    person.serving_res = {}
                    
                    res = detect_waiter_serving(frame, person.bbox, tracker.yolo, mp_hands, mp_pose)
                    person.is_serving = res.get('is_serving', False)
                    person.is_order_taking = res.get('is_order_taking', False)
                    person.serving_res = res
                    
                    wid = getattr(person, "session_id", f"T{person.track_id}")
                    if frame_num % 10 == 0:  # Log every 10 frames to avoid spam
                        print(f"  [DEBUG-SERVE] F:{frame_num} waiter={wid} | is_serving={person.is_serving} | is_order={person.is_order_taking} | conf={res.get('confidence',0):.2f} | methods={res.get('methods',{})}")
                    
                    # ── Hand-to-table centroid matching for FOOD SERVED ──
                    # Use the waiter's serving hand position to find the nearest table
                    if person.is_serving:
                        hand_pos = res.get('serving_hand_pos')
                        if hand_pos:
                            hx, hy = hand_pos
                        else:
                            # Fallback: use bottom-center of waiter bbox
                            x1, y1, x2, y2 = person.bbox
                            hx, hy = (x1 + x2) / 2.0, float(y2)
                        
                        best_tid = None
                        best_dist = float('inf')
                        for tid, t_info in tables.items():
                            cx, cy = t_info["center"]
                            dist = ((hx - cx)**2 + (hy - cy)**2)**0.5
                            if dist < best_dist:
                                best_dist = dist
                                best_tid = tid
                        
                        # Mark the nearest table as food served (within 400px max)
                        if best_tid and best_dist < 400:
                            food_served_tables[best_tid] = frame_time
                            print(f"[PIPELINE] 🍽️ FOOD SERVED at {best_tid} by waiter {wid} (hand→centroid dist={best_dist:.0f}px) F:{frame_num}")
                            if wid not in waiter_last_serving_log_time or frame_time - waiter_last_serving_log_time[wid] > 15.0:
                                serving_logger.log_serving(
                                    waiter_id=wid,
                                    table_id=best_tid,
                                    food_type=res.get('food_type', 'food'),
                                    frame_num=frame_num,
                                    confidence=res.get('confidence', 1.0)
                                )
                                waiter_last_serving_log_time[wid] = frame_time

            # ── Step 1b: Feed dwell points for auto-ROI learning ──
            for person in persons:
                table_mgr.record_customer(person, frame_time)

            # ── Step 1c: Periodic dwell-clustering refresh ────────
            if table_mgr.maybe_refresh(frame_time):
                tables = table_mgr.get_tables()
                table_ids = table_mgr.get_table_ids()
                # Hot-reload downstream modules with new tables
                occupancy = OccupancyEngine(table_ids, tables)
                cleanliness = CleanlinessEngine(table_ids)
                renderer = Renderer(tables)
                print(f"[PIPELINE] Hot-reloaded {len(tables)} table(s)")

            # ── Step 2: Assign persons to tables ───────────────
            for person in persons:
                if person.role == "waiter":
                    best_table = None
                    best_dist = -float('inf')
                    for tid, t_info in tables.items():
                        poly = np.array(t_info["polygon"], dtype=np.int32)
                        dist = cv2.pointPolygonTest(poly, person.bottom_center, measureDist=True)
                        if dist > best_dist:
                            best_dist = dist
                            best_table = tid
                    if best_table and best_dist >= -180.0:
                        person.assigned_table = best_table
                    else:
                        person.assigned_table = None
                else:
                    person.assigned_table = assign_to_table(person.bottom_center, tables)

            # ── Step 3: Session Management (Re-ID) ─────────────
            resumed_sessions = session_manager.update(persons, frame_time, frame_shape=frame.shape, tables=tables)
            # No longer adjusting entry time in DB to ensure the session duration captures the entire visit including temporary absences
            # for cid, absent_dur in resumed_sessions.items():
            #     if cid in active_db_sessions:
            #         db.adjust_customer_session_entry_time(active_db_sessions[cid], absent_dur)
            #         print(f"[PIPELINE] Adjusted entry time in DB for session {cid} by {absent_dur:.1f}s")

            # Sync session roles back to tracker's locked_waiters and vice versa
            for person in persons:
                if person.session_id:
                    sid = person.session_id
                    sess_role = session_manager.active_sessions[sid]["role"]
                    if sess_role == "waiter":
                        person.role = "waiter"
                        tracker.locked_waiters.add(person.track_id)
                        if tracker.waiter_hits[person.track_id] < 12:
                            tracker.waiter_hits[person.track_id] = 12
                    elif person.role == "customer":
                        session_manager.active_sessions[sid]["role"] = "customer"

            # ── Step 4: Update occupancy ───────────────────────
            occupancy.update(persons, frame_time)
            occupancy_data = occupancy.get_all_status(frame_time)

            # Update occupancy locking states based on active customer DB sessions
            for occ in occupancy_data:
                tid = occ["table_id"]
                if occ["is_occupied"]:
                    table_is_locked_occupied[tid] = True
                elif table_is_locked_occupied.get(tid, False):
                    # Stay locked if there is still an active session for this table
                    has_active = any(active_customer_tables.get(cid) == tid for cid in active_db_sessions)
                    if not has_active:
                        table_is_locked_occupied[tid] = False

            # Modify occupancy_data and table properties to use is_occupied_effective
            for occ in occupancy_data:
                tid = occ["table_id"]
                is_occupied_effective = table_is_locked_occupied.get(tid, False)
                occ["is_occupied"] = is_occupied_effective
                occupancy.tables[tid].is_occupied = is_occupied_effective
                
                if is_occupied_effective:
                    if tid not in table_occupied_start_time:
                        table_occupied_start_time[tid] = frame_time
                    occupancy.tables[tid].occupied_start_time = table_occupied_start_time[tid]
                else:
                    table_occupied_start_time.pop(tid, None)
                    occupancy.tables[tid].occupied_start_time = None

            if frame_time - last_occ_log_time >= 3.0:
                for occ in occupancy_data:
                    db.log_occupancy(
                        timestamp=frame_time,
                        table_id=occ["table_id"],
                        occupancy_count=occ["customer_count"],
                        waiter_count=1 if occ["waiter_present"] else 0,
                        is_occupied=occ["is_occupied"]
                    )
                last_occ_log_time = frame_time

            # ── Step 5: Update cleanliness & DB Sessions ───────
            completed_sessions = []
            current_active_customers = set()

            for occ in occupancy_data:
                tid = occ["table_id"]
                table_obj = occupancy.tables[tid]
        
                for cid in table_obj.current_customers:
                    current_active_customers.add(cid)
                    if cid not in active_db_sessions:
                        try:
                            numeric_cid = int("".join(c for c in str(cid) if c.isdigit()))
                        except ValueError:
                            numeric_cid = 999
                        suuid = db.create_customer_session(customer_track_id=numeric_cid, table_id=tid, entry_time=frame_time)
                        active_db_sessions[cid] = suuid
                        active_customer_tables[cid] = tid
                        
                # 5b. Waiter DB Metrics
                if occ["waiter_present"]:
                    if tid not in table_waiter_first_seen:
                        table_waiter_first_seen[tid] = frame_time
                        # If customers just arrived, log waiter response time
                        if occ["is_occupied"] and table_obj.occupied_start_time:
                            db.log_waiter_metric(tid, table_obj.occupied_start_time, frame_time)
                else:
                    table_waiter_first_seen.pop(tid, None)

                # Log waiter visit to separate database if the table is occupied and waiter stands writing for 3-4 seconds
                if tid not in table_waiters_logged:
                    table_waiters_logged[tid] = set()
                if occ["is_occupied"]:
                    
                    if occ["waiter_present"]:
                        for wid in table_obj.current_waiters:
                            table_waiter_absent_since.pop((tid, wid), None)
                            
                            # Find waiter person to run serving/writing pose detection
                            waiter_person = None
                            for p in persons:
                                pid = getattr(p, "session_id", f"T{p.track_id}")
                                if pid == wid:
                                    waiter_person = p
                                    break
                            
                            is_writing = False
                            if waiter_person is not None:
                                is_writing = getattr(waiter_person, "is_order_taking", False)
                            
                            if is_writing:
                                if (tid, wid) not in waiter_order_writing_start:
                                    waiter_order_writing_start[(tid, wid)] = frame_time
                                else:
                                    write_duration = frame_time - waiter_order_writing_start[(tid, wid)]
                                    if write_duration >= 3.0:  # standing writing for 3-4 seconds
                                        if wid not in table_waiters_logged[tid]:
                                            log_waiter_visit_to_separate_db(wid, tid, frame_time)
                                            table_waiters_logged[tid].add(wid)
                                            print(f"[PIPELINE] Logged waiter {wid} visit at occupied {tid} as order taken (writing for {write_duration:.1f}s)")
                            else:
                                waiter_order_writing_start.pop((tid, wid), None)

                # Also show ORDER TAKEN/absent status at ANY table where waiter is present but not occupied
                if occ["waiter_present"] and not occ["is_occupied"]:
                                
                    # Flash if any active waiter has taken an order during this visit
                    if any(wid in table_waiters_logged[tid] for wid in table_obj.current_waiters):
                        order_taken_tables[tid] = True
                    else:
                        order_taken_tables[tid] = False
                                
                    # If waiter leaves the table, track their absence. 
                    # Remove them from table_waiters_logged after 5.0 seconds of absence.
                    for wid in list(table_waiters_logged[tid]):
                        if wid not in table_obj.current_waiters:
                            if (tid, wid) not in table_waiter_absent_since:
                                table_waiter_absent_since[(tid, wid)] = frame_time
                            elif frame_time - table_waiter_absent_since[(tid, wid)] > 5.0:
                                table_waiters_logged[tid].remove(wid)
                                table_waiter_absent_since.pop((tid, wid), None)
                                waiter_order_writing_start.pop((tid, wid), None)
                else:
                    table_waiters_logged.pop(tid, None)
                    order_taken_tables[tid] = False
                    for key in list(table_waiter_absent_since.keys()):
                        if key[0] == tid:
                            table_waiter_absent_since.pop(key, None)
                    for key in list(waiter_order_writing_start.keys()):
                        if key[0] == tid:
                            waiter_order_writing_start.pop(key, None)
                
                # Condition: Only trigger visual scan every 5 frames for vacant tables to save memory/GPU
                live_obj_count = 0
                if not occ["is_occupied"] and frame_num % 5 == 0:
                    pts = occupancy.table_polygons.get(tid)
                    if pts is not None:
                        live_obj_count = plate_detector.detect_dirty_objects(frame, pts)
                
                session = cleanliness.update(
                    table_id=tid,
                    is_occupied=occ["is_occupied"],
                    waiter_present=occ["waiter_present"],
                    dirty_object_count=live_obj_count,
                    frame_time=frame_time,
                )
                
                # --- Align table occupied start time with active customers ---
                t_state = cleanliness.tables.get(tid)
                if t_state and t_state.state == "OCCUPIED":
                    active_tids = table_obj.current_customers
                    start_times = []
                    for p in persons:
                        pid = getattr(p, "session_id", f"T{p.track_id}")
                        if pid in active_tids:
                            start_times.append(p.first_seen)
                    if start_times:
                        t_state.occupied_start_time = min(start_times)
                        table_occupied_start_time[tid] = min(start_times)
                        table_obj.occupied_start_time = min(start_times)
                
                # 5c. DB Table State Transitions
                new_state = cleanliness.get_state(tid)["state"]
                if previous_table_states.get(tid) != new_state:
                    db.log_table_state(tid, new_state, frame_time)
                    previous_table_states[tid] = new_state

                if session:
                    completed_sessions.append(session)
            cleanliness_states = cleanliness.get_all_states()

            # 5d. Close Lost DB Sessions (with 5-minute grace period)
            missing_customers = set(active_db_sessions.keys()) - current_active_customers
            
            # Start grace timer for newly missing customers
            for cid in missing_customers:
                if cid not in lost_customer_timers:
                    lost_customer_timers[cid] = frame_time
                    print(f"[PIPELINE] Customer {cid} went missing (grace timer started)")
                    
            # Remove grace timer if customer returned
            for cid in list(lost_customer_timers.keys()):
                if cid in current_active_customers:
                    lost_customer_timers.pop(cid, None)
                    print(f"[PIPELINE] Customer {cid} returned within grace period")

            # Close sessions for customers missing longer than grace period (300 seconds)
            grace_period = 300.0
            to_close = []
            for cid, lost_time in list(lost_customer_timers.items()):
                if frame_time - lost_time > grace_period:
                    to_close.append(cid)

            for cid in to_close:
                lost_time = lost_customer_timers.pop(cid)
                db.close_customer_session(active_db_sessions[cid], lost_time)
                del active_db_sessions[cid]
                active_customer_tables.pop(cid, None)
                print(f"[PIPELINE] Grace period expired for customer {cid}. Closed session in DB.")

            # Clear food_served_tables entries older than 10 seconds
            for stid in list(food_served_tables.keys()):
                if frame_time - food_served_tables[stid] > 10.0:
                    food_served_tables.pop(stid)

            # ── Step 5: Render ─────────────────────────────────
            elapsed = time.time() - t0
            current_fps = 1.0 / elapsed if elapsed > 0 else 0
            annotated = renderer.render(
                frame, persons, occupancy_data, cleanliness_states, current_fps, frame_time, order_taken_tables, food_served_tables
            )
            writer.write(annotated)

            frame_num += 1

            # Progress
            if frame_num % 50 == 0:
                total_custs = sum(len(occupancy.tables[t].current_customers) for t in table_ids)
                total_waiters = sum(len(occupancy.tables[t].current_waiters) for t in table_ids)
                print(f"Frame {frame_num} | "
                      f"Persons: {len(persons)} | "
                      f"Customers: {total_custs} | "
                      f"Waiters: {total_waiters} | "
                      f"FPS: {current_fps:.1f}")
    except KeyboardInterrupt:
        print("\n[INFO] Pipeline interrupted by user. Finalizing and saving...")
    finally:
        # Close any remaining active database sessions at the end of the run
        for cid, suuid in active_db_sessions.items():
            exit_time = lost_customer_timers.get(cid, frame_num / fps)
            db.close_customer_session(suuid, exit_time)
        active_db_sessions.clear()
        active_customer_tables.clear()

        final_occ = occupancy.get_all_status(frame_num / fps)
        final_states = cleanliness.get_all_states()

        cap.release()
        writer.release()

    print(f"\n{'='*60}")
    print("Pipeline Complete!")
    print(f"{'='*60}")
    print(f"Output video: {args.out}")

    # Print final table summary
    print(f"\n{'='*60}")
    print("Table Summary")
    print(f"{'='*60}")
    for occ in final_occ:
        tid = occ["table_id"]
        state = final_states.get(tid, "?")
        print(f"  {tid}: {state} | "
              f"Visits: {occ['total_visits']} | "
              f"Peak: {occ['peak_occupancy']} | "
              f"Waiter visits: {occ['waiter_visits']}")


if __name__ == "__main__":
    main()