import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import List, Optional

# --- Data Structures ---

@dataclass
class Point3D:
    """Represents a 3D body landmark (e.g., from MediaPipe)."""
    x: float
    y: float
    z: float
    visibility: float = 1.0

@dataclass
class PoseLandmarks:
    """Container for key body points required for analysis."""
    nose: Point3D
    left_shoulder: Point3D
    right_shoulder: Point3D
    left_hip: Point3D
    right_hip: Point3D
    left_wrist: Point3D
    right_wrist: Point3D

class SwingPhase(Enum):
    """States for the Swing Detection State Machine."""
    IDLE = 0
    ADDRESS = 1        # User is set up over the ball
    BACKSWING = 2      # Club moving up
    TOP = 3            # Transition point
    DOWNSWING = 4      # Club moving down to ball
    IMPACT = 5         # Moment of contact (approximate)
    FOLLOW_THROUGH = 6 # Post-impact rotation
    COMPLETE = 7

# --- 1. Swing Detection State Machine ---

class SwingDetector:
    """
    Detects the start and end of a golf swing based on wrist height and velocity.
    Requirement: Automatically detect start and end of swing[cite: 13, 14].
    """
    def __init__(self):
        self.current_phase = SwingPhase.IDLE
        self.frame_history = [] # Buffer to store landmarks for scoring later
        
    def process_frame(self, landmarks: PoseLandmarks) -> SwingPhase:
        """
        Updates the state machine based on the current frame's landmarks.
        """
        # Calculate average wrist height (y-coordinate). 
        # Note: In computer vision, higher y often means lower on screen.
        wrist_y = (landmarks.left_wrist.y + landmarks.right_wrist.y) / 2
        hip_y = (landmarks.left_hip.y + landmarks.right_hip.y) / 2
        shoulder_y = (landmarks.left_shoulder.y + landmarks.right_shoulder.y) / 2

        # State Transitions
        if self.current_phase == SwingPhase.IDLE:
            # Detect Address: Wrists are significantly below hips (arms hanging down)
            if wrist_y > hip_y + 0.1: # Threshold for "below"
                self.current_phase = SwingPhase.ADDRESS
                self.frame_history = [] # Reset history for new swing

        elif self.current_phase == SwingPhase.ADDRESS:
            # Detect Backswing Start: Wrists begin to move upward (y decreases)
            if wrist_y < hip_y:
                self.current_phase = SwingPhase.BACKSWING
                print(">>> Swing Started ")

        elif self.current_phase == SwingPhase.BACKSWING:
            self.frame_history.append(landmarks)
            # Detect Top: Wrists are above shoulders
            if wrist_y < shoulder_y:
                self.current_phase = SwingPhase.TOP

        elif self.current_phase == SwingPhase.TOP:
            self.frame_history.append(landmarks)
            # Detect Downswing: Wrists start moving down rapidly (logic simplified)
            self.current_phase = SwingPhase.DOWNSWING

        elif self.current_phase == SwingPhase.DOWNSWING:
            self.frame_history.append(landmarks)
            # Detect Impact Zone: Wrists return to hip height
            if wrist_y > hip_y:
                self.current_phase = SwingPhase.IMPACT

        elif self.current_phase == SwingPhase.IMPACT:
            self.frame_history.append(landmarks)
            # Transition to Follow Through
            self.current_phase = SwingPhase.FOLLOW_THROUGH

        elif self.current_phase == SwingPhase.FOLLOW_THROUGH:
            self.frame_history.append(landmarks)
            # Detect End: Wrists are high again (above shoulders) and motion stops
            if wrist_y < shoulder_y:
                 # In a real app, check for velocity == 0 here
                self.current_phase = SwingPhase.COMPLETE
                print(">>> Swing Ended ")

        return self.current_phase

# --- 2. Performance Scoring Algorithm ---

class SwingScorer:
    """
    Analyzes the recorded swing frames and generates a score (0-100).
    Requirement: Generate 'Swing Accuracy Score' based on metrics[cite: 19, 20].
    """
    
    def calculate_score(self, swing_frames: List[PoseLandmarks]) -> dict:
        if not swing_frames:
            return {"total_score": 0, "breakdown": {}}

        # 1. Backswing Plane Consistency 
        # Logic: Calculate variance of hand positions from a fitted line
        plane_score = self._analyze_plane_consistency(swing_frames)

        # 2. Rotational Stability (Head Sway) 
        # Logic: Check how much the nose moves horizontally during the swing
        stability_score = self._analyze_stability(swing_frames)

        # 3. Downswing Alignment 
        # Logic: Compare backswing path vs downswing path
        alignment_score = self._analyze_downswing(swing_frames)

        # Weighted Total Score
        total_score = (0.4 * plane_score) + (0.3 * stability_score) + (0.3 * alignment_score)

        return {
            "total_score": int(total_score),
            "breakdown": {
                "plane_consistency": int(plane_score),
                "stability": int(stability_score),
                "downswing_alignment": int(alignment_score)
            }
        }

    def _analyze_plane_consistency(self, frames: List[PoseLandmarks]) -> float:
        # Extract wrist positions for the first half of the recorded frames (Backswing)
        backswing_frames = frames[:len(frames)//2]
        wrist_x_positions = [(f.left_wrist.x + f.right_wrist.x)/2 for f in backswing_frames]
        
        # Calculate standard deviation (lower is better consistency)
        deviation = np.std(wrist_x_positions)
        
        # Normalize to 0-100 score (Simplified heuristic)
        score = max(0, 100 - (deviation * 500)) 
        return score

    def _analyze_stability(self, frames: List[PoseLandmarks]) -> float:
        # Track Nose X position throughout swing
        nose_x = [f.nose.x for f in frames]
        
        # Calculate range of movement
        sway = max(nose_x) - min(nose_x)
        
        # Less sway = Higher score
        score = max(0, 100 - (sway * 300))
        return score

    def _analyze_downswing(self, frames: List[PoseLandmarks]) -> float:
        # Compare mid-backswing wrist X vs mid-downswing wrist X
        mid_idx = len(frames) // 2
        backswing_x = (frames[mid_idx - 5].left_wrist.x + frames[mid_idx - 5].right_wrist.x) / 2
        downswing_x = (frames[mid_idx + 5].left_wrist.x + frames[mid_idx + 5].right_wrist.x) / 2
        
        # Check if paths are similar (simple "over the top" check)
        diff = abs(backswing_x - downswing_x)
        
        score = max(0, 100 - (diff * 400))
        return score

# --- Example Usage Logic ---

if __name__ == "__main__":
    # Initialize systems
    detector = SwingDetector()
    scorer = SwingScorer()

    # Mock Data Stream (Simulating a video feed)
    # In a real app, these come from MediaPipe frame by frame
    mock_frames = []
    
    # 1. Simulate Address (Hands low)
    mock_frames.append(PoseLandmarks(
        nose=Point3D(0.5, 0.1, 0), left_shoulder=Point3D(0.6, 0.2, 0), right_shoulder=Point3D(0.4, 0.2, 0),
        left_hip=Point3D(0.55, 0.5, 0), right_hip=Point3D(0.45, 0.5, 0),
        left_wrist=Point3D(0.5, 0.8, 0), right_wrist=Point3D(0.5, 0.8, 0)
    ))
    
    # 2. Simulate Backswing (Hands moving up)
    mock_frames.append(PoseLandmarks(
        nose=Point3D(0.5, 0.1, 0), left_shoulder=Point3D(0.6, 0.2, 0), right_shoulder=Point3D(0.4, 0.2, 0),
        left_hip=Point3D(0.55, 0.5, 0), right_hip=Point3D(0.45, 0.5, 0),
        left_wrist=Point3D(0.7, 0.3, 0), right_wrist=Point3D(0.7, 0.3, 0)
    ))

    # Process Frames
    for frame in mock_frames:
        state = detector.process_frame(frame)
        print(f"Current State: {state.name}")
        
    # Simulate Swing Completion manually for demo
    detector.current_phase = SwingPhase.COMPLETE
    
    # Generate Insights
    if detector.current_phase == SwingPhase.COMPLETE:
        results = scorer.calculate_score(detector.frame_history)
        print("\n--- Swing Analysis Report ---")
        print(f"Final Score: {results['total_score']}/100")
        print(f"Stability Score: {results['breakdown']['stability']}")
        print(f"Plane Consistency: {results['breakdown']['plane_consistency']}")
