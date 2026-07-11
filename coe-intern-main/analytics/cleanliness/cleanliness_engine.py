"""
Cleanliness Engine — Rule-based table state machine.

States:
    CLEAN     → no objects on table, no customers
    OCCUPIED  → customers present at table
    DIRTY     → customers left, dishes/trash remain
    CLEANING  → waiter present at dirty table

Transitions:
    CLEAN    + customer_arrives           → OCCUPIED
    OCCUPIED + customer_leaves            → wait DIRTY_DELAY → DIRTY (if dishes remain)
    OCCUPIED + customer_leaves            → CLEAN (if no dishes)
    DIRTY    + waiter_present             → CLEANING
    CLEANING + objects_cleared            → CLEAN
"""


class TableCleanlinessState:
    VALID_STATES = {"CLEAN", "OCCUPIED", "TEMPORARY_ABSENCE", "DIRTY"}

    def __init__(self, table_id: str):
        self.table_id = table_id
        self.state = "CLEAN"
        self.dirty_object_count = 0
        self.customer_left_time = None    
        self.state_history = []           
        self.occupied_start_time = None    

    def _transition(self, new_state: str, frame_time: float) -> dict | None:
        # update state and record history, return session info if transitioning from OCCUPIED to CLEAN
        completed_session = None
        if new_state != self.state:
            if new_state == "OCCUPIED" and self.occupied_start_time is None:
                self.occupied_start_time = frame_time
                
            elif new_state == "CLEAN" and self.occupied_start_time is not None:
                duration_sec = int(frame_time - self.occupied_start_time)
                mins = duration_sec // 60
                secs = duration_sec % 60
                print(f"[TIMER] {self.table_id} was occupied for {mins} minutes {secs} seconds and is now clean.")
                
                completed_session = {
                    "table_id": self.table_id,
                    "start_time": self.occupied_start_time,
                    "end_time": frame_time,
                    "duration_sec": duration_sec
                }
                
                self.occupied_start_time = None

            self.state_history.append((frame_time, self.state, new_state))
            self.state = new_state
            
        return completed_session


class CleanlinessEngine:
    
    TEMPORARY_ABSENCE_LIMIT = 5      
    DIRTY_DELAY_SECONDS = 30          
    DIRTY_OBJECT_THRESHOLD = 1        
    CLEANING_CLEAR_THRESHOLD = 1      

    def __init__(self, table_ids: list[str]):
        self.tables = {}
        for tid in table_ids:
            self.tables[tid] = TableCleanlinessState(table_id=tid)

    def update(self, table_id: str, is_occupied: bool, waiter_present: bool,
               dirty_object_count: int, frame_time: float) -> dict | None:
        
        if table_id not in self.tables:
            return None

        t = self.tables[table_id]
        t.dirty_object_count = dirty_object_count
        completed_session = None

        if t.state == "CLEAN":
            if is_occupied:
                completed_session = t._transition("OCCUPIED", frame_time)
                t.customer_left_time = None

        elif t.state == "OCCUPIED":
            if not is_occupied:
                t.customer_left_time = frame_time
                completed_session = t._transition("TEMPORARY_ABSENCE", frame_time)

        elif t.state == "TEMPORARY_ABSENCE":
            if is_occupied:
                completed_session = t._transition("OCCUPIED", frame_time)
                t.customer_left_time = None
            elif t.customer_left_time and (frame_time - t.customer_left_time > self.TEMPORARY_ABSENCE_LIMIT):
                if dirty_object_count >= self.DIRTY_OBJECT_THRESHOLD:
                    completed_session = t._transition("DIRTY", frame_time)
                else:
                    completed_session = t._transition("CLEAN", frame_time)

        elif t.state == "DIRTY":
            if is_occupied:
                completed_session = t._transition("OCCUPIED", frame_time)
            elif dirty_object_count < self.CLEANING_CLEAR_THRESHOLD:
                completed_session = t._transition("CLEAN", frame_time)
                
        return completed_session

    def get_state(self, table_id: str) -> dict:
        if table_id in self.tables:
            t = self.tables[table_id]
            return {"state": t.state, "occupied_start_time": t.occupied_start_time}
        return {"state": "UNKNOWN", "occupied_start_time": None}

    def get_all_states(self) -> dict:
        return {tid: {"state": t.state, "occupied_start_time": t.occupied_start_time} for tid, t in self.tables.items()}

    def get_state_history(self, table_id: str) -> list:
        if table_id in self.tables:
            return self.tables[table_id].state_history
        return []
