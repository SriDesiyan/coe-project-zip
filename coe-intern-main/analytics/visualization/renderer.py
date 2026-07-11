"""
Renderer — Overlay visualization for the analytics pipeline.

Draws table polygons, occupancy counts, cleanliness state,
tracked persons, and FPS on each frame.

Color coding:
    GREEN  = CLEAN
    RED    = DIRTY
    YELLOW = CLEANING
    BLUE   = OCCUPIED
"""
import cv2
import numpy as np


STATE_COLORS = {
    "CLEAN":    (0, 200, 0),      # green
    "DIRTY":    (0, 0, 200),      # red
    "CLEANING": (0, 200, 200),    # yellow
    "OCCUPIED": (200, 100, 0),    # blue
    "TEMPORARY_ABSENCE": (255, 0, 255), # purple
    "UNKNOWN":  (128, 128, 128),  # gray
}

ROLE_COLORS = {
    "waiter":   (0, 0, 255),    # red
    "customer": (0, 255, 0),    # green
}


class Renderer:
    """Draws all analytics overlays on video frames."""

    def __init__(self, tables: dict):
        """
        Args:
            tables: dict of table_id -> {"polygon": [...], "center": [cx, cy]}
        """
        self.tables = tables

    def draw_table_polygons(self, frame, cleanliness_states: dict, occupancy_data: list, frame_time: float, order_taken_tables: dict = None, food_served_tables: dict = None):
        """Draw table ROI polygons with color-coded state and occupancy labels."""
        overlay = frame.copy()

        # Build occupancy lookup
        occ_lookup = {}
        for occ in occupancy_data:
            occ_lookup[occ["table_id"]] = occ

        for table_id, table_info in self.tables.items():
            poly = np.array(table_info["polygon"], dtype=np.int32)
            state_info = cleanliness_states.get(table_id, {"state": "UNKNOWN", "occupied_start_time": None})
            state = state_info["state"]
            color = STATE_COLORS.get(state, (128, 128, 128))

            # Filled polygon with transparency
            cv2.fillPoly(overlay, [poly], color)

            # Polygon outline
            cv2.polylines(frame, [poly], isClosed=True, color=color, thickness=2)

            # Table label
            cx, cy = int(table_info["center"][0]), int(table_info["center"][1])

            # Table ID + state
            label = f"{table_id}"
            cv2.putText(frame, label, (cx - 40, cy - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            # State label
            cv2.putText(frame, state, (cx - 40, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Customer count and Order Waiting Time
            occ = occ_lookup.get(table_id, {})
            count = occ.get("customer_count", 0)
            if count > 0:
                cv2.putText(frame, f"Customers: {count}", (cx - 40, cy + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                            
            # Occupancy Time label
            if state in ("OCCUPIED", "TEMPORARY_ABSENCE") and state_info.get("occupied_start_time") is not None:
                occ_sec = int(frame_time - state_info["occupied_start_time"])
                h = occ_sec // 3600
                m = (occ_sec % 3600) // 60
                s = occ_sec % 60
                time_str = f"time: {h}:{m:02d}:{s:02d}"
                
                # Draw red box with black text
                box_x, box_y = cx - 50, cy + 35
                cv2.rectangle(frame, (box_x, box_y), (box_x + 160, box_y + 40), (40, 40, 220), -1)
                cv2.putText(frame, "Occupancy Time", (box_x + 5, box_y + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.putText(frame, time_str, (box_x + 5, box_y + 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # Order Taken flashing label
            if order_taken_tables and order_taken_tables.get(table_id, False):
                # Flash at 2Hz (4 times a second toggling)
                flash_on = int(frame_time * 4) % 2 == 0
                if flash_on:
                    box_x, box_y = cx - 50, cy + 80
                    cv2.rectangle(frame, (box_x, box_y), (box_x + 160, box_y + 110), (0, 200, 200), -1) # Yellow box
                    cv2.putText(frame, "ORDER TAKEN", (box_x + 10, box_y + 21),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

            # Food Served flashing label (bright orange box for contrast)
            if food_served_tables and table_id in food_served_tables:
                flash_on = int(frame_time * 4) % 2 == 0
                if flash_on:
                    # Position below ORDER TAKEN if present, else below occupancy timer
                    has_order = order_taken_tables and order_taken_tables.get(table_id, False)
                    fs_box_y = cy + (195 if has_order else 80)
                    fs_box_x = cx - 50
                    cv2.rectangle(frame, (fs_box_x, fs_box_y), (fs_box_x + 170, fs_box_y + 32), (0, 120, 255), -1)  # Bright orange box (BGR)
                    cv2.rectangle(frame, (fs_box_x, fs_box_y), (fs_box_x + 170, fs_box_y + 32), (255, 255, 255), 2)  # White border
                    cv2.putText(frame, "FOOD SERVED", (fs_box_x + 12, fs_box_y + 23),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)  # White text

        # Blend transparent overlay
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

        return frame

    def draw_persons(self, frame, persons, frame_time: float):
        """Draw tracked person bounding boxes with ID, role, and timer."""
        for person in persons:
            if not person.confirmed:
                continue

            x1, y1, x2, y2 = person.bbox
            color = ROLE_COLORS.get(person.role, (128, 128, 128))

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label box above person
            if person.role == "customer":
                # Calculate duration in restaurant
                duration = int(frame_time - person.first_seen)
                h = duration // 3600
                m = (duration % 3600) // 60
                s = duration % 60
                time_str = f"{h}:{m:02d}:{s:02d}"
                
                # Black background with yellow text
                box_h = 35
                (tw, _), _ = cv2.getTextSize("Customer", cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                (tw2, _), _ = cv2.getTextSize(time_str, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                box_w = max(tw, tw2) + 10
                
                cv2.rectangle(frame, (x1, y1 - box_h - 5), (x1 + box_w, y1), (0, 0, 0), -1)
                cv2.putText(frame, "Customer", (x1 + 5, y1 - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, time_str, (x1 + 5, y1 - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            else:
                # Standard waiter label
                waiter_id = person.session_id if person.session_id else f"T{person.track_id}"
                text = f"Waiter ID:{waiter_id}"
                if getattr(person, "is_serving", False):
                    text += " - SERVING FOOD"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
                cv2.putText(frame, text, (x1, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return frame

    def draw_fps(self, frame, fps: float):
        """Draw FPS counter."""
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        return frame

    def draw_summary_panel(self, frame, occupancy_data: list, cleanliness_states: dict):
        """Draw a summary panel in the top-right corner."""
        h, w = frame.shape[:2]
        panel_w = 280
        panel_h = 30 + len(self.tables) * 30
        x_start = w - panel_w - 10
        y_start = 10

        # Background
        cv2.rectangle(frame, (x_start, y_start),
                      (x_start + panel_w, y_start + panel_h), (0, 0, 0), -1)
        cv2.rectangle(frame, (x_start, y_start),
                      (x_start + panel_w, y_start + panel_h), (255, 255, 255), 1)

        # Header
        cv2.putText(frame, "Table Analytics", (x_start + 10, y_start + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Per-table rows
        occ_lookup = {o["table_id"]: o for o in occupancy_data}
        for i, table_id in enumerate(self.tables):
            y = y_start + 45 + i * 25
            state_info = cleanliness_states.get(table_id, {"state": "UNKNOWN"})
            state = state_info["state"]
            color = STATE_COLORS.get(state, (128, 128, 128))
            occ = occ_lookup.get(table_id, {})
            count = occ.get("customer_count", 0)

            # Color dot
            cv2.circle(frame, (x_start + 15, y - 4), 5, color, -1)

            text = f"{table_id}: {state} | {count} cust"
            cv2.putText(frame, text, (x_start + 28, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        return frame

    def render(self, frame, persons, occupancy_data, cleanliness_states, fps, frame_time: float, order_taken_tables: dict = None, food_served_tables: dict = None):
        """Full render pass — draw everything."""
        frame = self.draw_table_polygons(frame, cleanliness_states, occupancy_data, frame_time, order_taken_tables, food_served_tables)
        frame = self.draw_persons(frame, persons, frame_time)
        frame = self.draw_summary_panel(frame, occupancy_data, cleanliness_states)
        frame = self.draw_fps(frame, fps)
        return frame
