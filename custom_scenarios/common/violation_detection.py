"""Violation detection utilities using Clingo ASP solver."""

import subprocess
import re
import logging
import os
from typing import List, Dict, Tuple, Set


def run_clingo(detector_path: str, facts_path: str) -> str:
    """
    Run Clingo with detector rules and facts.

    Args:
        detector_path: Path to the detector.lp file
        facts_path: Path to the facts.lp file

    Returns:
        Clingo output as string
    """
    try:
        result = subprocess.run(
            ['clingo', detector_path, facts_path],
            capture_output=True,
            text=True,
            timeout=30
        )
        return result.stdout
    except subprocess.TimeoutExpired:
        logging.error(f"Clingo timeout for {detector_path} with {facts_path}")
        return ""
    except FileNotFoundError:
        logging.error("Clingo not found. Please install: pip install clingo")
        return ""
    except Exception as e:
        logging.error(f"Error running Clingo: {e}")
        return ""


def parse_violations(clingo_output: str) -> Dict[str, List[Tuple]]:
    """
    Parse Clingo output to extract violations.

    Args:
        clingo_output: Raw output from Clingo

    Returns:
        Dictionary mapping violation predicates to lists of their arguments
        Example: {'crossed_on_red': [(0,), (1,)], 'violation': [(1, 2, 100)]}
    """
    violations = {}

    # Look for answer sets in Clingo output
    answer_set_match = re.search(r'Answer: \d+\n(.+?)(?:\n|$)', clingo_output, re.MULTILINE)
    if not answer_set_match:
        return violations

    answer_set = answer_set_match.group(1)

    # Parse predicates from answer set
    # Matches patterns like: predicate(arg1,arg2,arg3)
    predicate_pattern = r'(\w+)\(([\d,\s\w]+)\)'
    matches = re.finditer(predicate_pattern, answer_set)

    for match in matches:
        predicate_name = match.group(1)
        args_str = match.group(2)

        # Parse arguments
        args = tuple(arg.strip() for arg in args_str.split(','))

        if predicate_name not in violations:
            violations[predicate_name] = []
        violations[predicate_name].append(args)

    return violations


def extract_violation_frames(violations: Dict[str, List[Tuple]]) -> Set[int]:
    """
    Extract frame numbers from parsed violations.

    Args:
        violations: Dictionary of parsed violations

    Returns:
        Set of frame numbers where violations occurred
    """
    frames = set()

    # Common patterns for frame numbers in violations:
    # - crossed_on_red(run, frame)
    # - violation(vehicle_id, frame)
    # - violation(vehicle_id1, vehicle_id2, frame)

    for predicate_name, violation_list in violations.items():
        for args in violation_list:
            # Try to find frame numbers (usually integers in the arguments)
            for arg in args:
                try:
                    # Attempt to parse as integer - if successful, might be a frame
                    frame = int(arg)
                    # Frame numbers are typically non-negative
                    if frame >= 0:
                        frames.add(frame)
                except ValueError:
                    continue

    return frames


def detect_violations_and_frames(detector_path: str, facts_path: str) -> Tuple[Dict[str, List[Tuple]], Set[int]]:
    """
    Run violation detection and extract frame numbers.

    Args:
        detector_path: Path to the detector.lp file
        facts_path: Path to the facts.lp file

    Returns:
        Tuple of (violations dict, set of frame numbers)
    """
    clingo_output = run_clingo(detector_path, facts_path)

    if not clingo_output:
        logging.warning(f"No output from Clingo for {facts_path}")
        return {}, set()

    # Check if UNSATISFIABLE (no violations)
    if "UNSATISFIABLE" in clingo_output:
        logging.info(f"No violations detected in {facts_path}")
        return {}, set()

    violations = parse_violations(clingo_output)
    frames = extract_violation_frames(violations)

    logging.info(f"Detected {len(violations)} violation types across {len(frames)} frames")

    return violations, frames


def save_violation_images(camera, frames_to_save: Set[int], save_dir: str, frame_images: Dict[int, any]):
    """
    Save images for frames where violations occurred.

    Args:
        camera: CARLA camera sensor (not used if frame_images provided)
        frames_to_save: Set of frame numbers to save
        save_dir: Directory to save images
        frame_images: Dictionary mapping frame numbers to CARLA images
    """
    os.makedirs(save_dir, exist_ok=True)

    saved_count = 0
    for frame_num in sorted(frames_to_save):
        if frame_num in frame_images:
            image = frame_images[frame_num]
            image_path = os.path.join(save_dir, f'violation_frame_{frame_num:04d}.png')
            image.save_to_disk(image_path)
            saved_count += 1

    logging.info(f"Saved {saved_count} violation images to {save_dir}")
