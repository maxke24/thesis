#!/usr/bin/env python3
"""
Multi-object tracking using YOLOv8 on simulation videos.
Generates ASP facts files with vehicle positions and traffic light states.

Uses cv_config.py to select which scenario to process.
Change cv_config.SCENARIO to process different violations.
"""

from collections import defaultdict
import cv2
import numpy as np
import os
from pathlib import Path
from ultralytics import YOLO
import cv_config  # Import configuration

def main():
    """Main processing function."""
    # Validate paths before starting
    cv_config.validate_paths()

    # Load the YOLO model once
    model = YOLO(str(cv_config.YOLO_MODEL_PATH))

    # Root directory containing simulations (from config)
    root_dir = cv_config.get_scenario_simulations_dir()

    # Get traffic light pixel coordinates for current scenario
    traffic_light_pixel = cv_config.get_traffic_light_pixel()

    print(f"Processing scenario: {cv_config.SCENARIO}")
    print(f"Simulations directory: {root_dir}")
    print(f"Traffic light pixel: {traffic_light_pixel}")
    print(f"YOLO model: {cv_config.YOLO_MODEL_PATH}")
    print(f"Slow mode: {cv_config.SLOW_MODE}")
    print("=" * 70)

    # Iterate over all simulation folders
    for folder in sorted(os.listdir(root_dir)):
        if not folder.startswith("simulation_"):
            continue  # skip non-simulation folders

        sim = folder.split("_")[1]  # extract number
        video_path = os.path.join(str(root_dir), folder, f"simulation_{sim}.mp4")

        if not os.path.exists(video_path):
            print(f"Skipping {folder}, no video found")
            continue

        print(f"Processing {video_path} ...")

        cap = cv2.VideoCapture(video_path)

        # Output facts file to scenario directory
        output_dir = cv_config.SCENARIO_DIR
        facts_file_path = output_dir / f"simulation_{sim}_tracks.lp"
        facts_file = open(facts_file_path, "w")

        track_history = defaultdict(lambda: [])
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0:  # fallback if fps not detected
            fps = 24
        frame_num = 0

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            frame_num += 1

            # Traffic light detection (only if configured for this scenario)
            if traffic_light_pixel is not None:
                y, x = traffic_light_pixel
                if y < frame.shape[0] and x < frame.shape[1]:
                    b, g, r = frame[y, x]  # OpenCV is BGR
                    if g > r and g > b:    # green dominates
                        facts_file.write(f"traffic_light({sim}, {frame_num}, green).\n")
                        if cv_config.SLOW_MODE:
                            print("traffic light is green")
                    elif r > g and r > b:  # red dominates
                        facts_file.write(f"traffic_light({sim}, {frame_num}, red).\n")
                        if cv_config.SLOW_MODE:
                            print("traffic light is red")
                    else:
                        facts_file.write(f"traffic_light({sim}, {frame_num}, orange).\n")
                        if cv_config.SLOW_MODE:
                            print("traffic light unclear")

            # Run YOLO tracking
            result = model.track(frame, persist=True, conf=cv_config.CONFIDENCE_THRESHOLD)[0]

            if result.boxes and result.boxes.is_track:
                boxes = result.boxes.xywh.cpu()
                track_ids = result.boxes.id.int().cpu().tolist()

                frame = result.plot()

                for box, track_id in zip(boxes, track_ids):
                    x, y, w, h = box
                    track = track_history[track_id]
                    track.append((float(x), float(y)))
                    if len(track) > 30:
                        track.pop(0)

                    points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [points], isClosed=False, color=(230, 230, 230), thickness=1)

                    # Calculate direction from tracking history and determine front edge line
                    a, b, c = 0, 0, 0
                    if len(track) >= 2:
                        # Calculate velocity vector
                        dx = track[-1][0] - track[-2][0]
                        dy = track[-1][1] - track[-2][1]

                        # Determine which edge is the front based on direction of movement
                        if abs(dx) > abs(dy):  # Horizontal movement dominates
                            if dx > 0:  # Moving right, front is right edge
                                a, b = 1, 0
                                c = -(x + w/2)
                            else:  # Moving left, front is left edge
                                a, b = 1, 0
                                c = -(x - w/2)
                        else:  # Vertical movement dominates
                            if dy > 0:  # Moving down, front is bottom edge
                                a, b = 0, 1
                                c = -(y + h/2)
                            else:  # Moving up, front is top edge
                                a, b = 0, 1
                                c = -(y - h/2)

                        # Draw the front edge line on the frame
                        frame_h, frame_w = frame.shape[:2]
                        if a == 1 and b == 0:  # Vertical line: x = -c
                            line_x = int(-c)
                            cv2.line(frame, (line_x, 0), (line_x, frame_h), (0, 255, 0), 2)
                        elif a == 0 and b == 1:  # Horizontal line: y = -c
                            line_y = int(-c)
                            cv2.line(frame, (0, line_y), (frame_w, line_y), (0, 255, 0), 2)

                    # Write clingo fact: pos(Sim, Time, Id, X, Y, A, B, C, Lane, Road)
                    facts_file.write(f"pos({sim},{frame_num},{track_id},{int(x)},{int(y)},{int(a)},{int(b)},{int(c)},_,_).\n")

            cv2.imshow("YOLO11 Tracking", frame)

            if cv_config.SLOW_MODE:
                delay = int(1000 / fps * 0.5)  # slower playback
            else:
                delay = 1  # fastest possible (no artificial slowdown)

            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break

        facts_file.close()
        cap.release()
        print(f"Facts file written to: {facts_file_path}")

    cv2.destroyAllWindows()
    print("\n" + "=" * 70)
    print(f"All simulations processed for scenario: {cv_config.SCENARIO}")
    print(f"Facts files saved to: {cv_config.SCENARIO_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
