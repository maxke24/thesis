#!/usr/bin/env python3
"""
Convert simulation images to MP4 video.

Usage:
    # Use config file to process all simulations in configured scenario
    python images_to_video.py

    # Process specific images folder
    python images_to_video.py <images_folder> [output_video.mp4] [--fps FPS]

    # Process specific simulation number from configured scenario
    python images_to_video.py --sim 0

Example:
    python images_to_video.py  # Process all simulations in cv_config.py
    python images_to_video.py --sim 0  # Process simulation_0 only
    python images_to_video.py red_light_violation/simulations/simulation_0/images/
    python images_to_video.py red_light_violation/simulations/simulation_0/images/ output.mp4 --fps 20
"""

import cv2
import os
import sys
import argparse
from pathlib import Path
import re
import cv_config  # Import configuration


def natural_sort_key(filename):
    """Extract frame number for proper sorting (image_0005.png -> 5)."""
    match = re.search(r'image_(\d+)', filename)
    if match:
        return int(match.group(1))
    return 0


def create_video_from_images(images_folder, output_video=None, fps=20):
    """
    Create MP4 video from PNG images in a folder.

    Args:
        images_folder: Path to folder containing image_*.png files
        output_video: Output video path (default: <images_folder>/simulation_video.mp4)
        fps: Frames per second (default: 20, matching CARLA synchronous mode)
    """
    images_path = Path(images_folder)

    if not images_path.exists():
        print(f"Error: Folder '{images_folder}' does not exist")
        return False

    # Find all PNG images
    image_files = sorted(
        [f for f in images_path.glob("image_*.png")],
        key=lambda x: natural_sort_key(x.name)
    )

    if not image_files:
        print(f"Error: No image_*.png files found in '{images_folder}'")
        return False

    print(f"Found {len(image_files)} images")

    # Read first image to get dimensions
    first_frame = cv2.imread(str(image_files[0]))
    if first_frame is None:
        print(f"Error: Could not read first image '{image_files[0]}'")
        return False

    height, width, _ = first_frame.shape
    print(f"Video dimensions: {width}x{height}")
    print(f"Frame rate: {fps} FPS")

    # Set output path
    if output_video is None:
        output_video = images_path.parent / "simulation_video.mp4"
    else:
        output_video = Path(output_video)

    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))

    if not out.isOpened():
        print("Error: Could not open video writer")
        return False

    print(f"Creating video: {output_video}")

    # Write frames
    for i, img_path in enumerate(image_files):
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"Warning: Could not read '{img_path}', skipping")
            continue

        out.write(frame)

        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(image_files)} frames")

    out.release()
    print(f"\nVideo created successfully: {output_video}")

    # Calculate video duration
    duration = len(image_files) / fps
    print(f"Duration: {duration:.2f} seconds ({len(image_files)} frames @ {fps} FPS)")

    return True


def process_all_simulations():
    """Process all simulations in the configured scenario."""
    cv_config.validate_paths()

    simulations_dir = cv_config.get_scenario_simulations_dir()

    # Find all simulation folders
    sim_folders = sorted([
        d for d in simulations_dir.iterdir()
        if d.is_dir() and d.name.startswith('simulation_')
    ])

    if not sim_folders:
        print(f"No simulation folders found in {simulations_dir}")
        return False

    print(f"Processing {len(sim_folders)} simulations from scenario: {cv_config.SCENARIO}")
    print(f"Simulations directory: {simulations_dir}\n")

    success_count = 0
    for sim_folder in sim_folders:
        images_folder = sim_folder / "images"
        if not images_folder.exists():
            print(f"Warning: No images folder in {sim_folder}, skipping")
            continue

        output_video = sim_folder / f"{sim_folder.name}.mp4"

        print(f"\n{'='*60}")
        print(f"Processing: {sim_folder.name}")
        print(f"{'='*60}")

        if create_video_from_images(str(images_folder), str(output_video), cv_config.DEFAULT_FPS):
            success_count += 1

    print(f"\n{'='*60}")
    print(f"Completed: {success_count}/{len(sim_folders)} videos created successfully")
    print(f"{'='*60}")

    return success_count > 0


def main():
    parser = argparse.ArgumentParser(
        description="Convert simulation images to MP4 video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all simulations from cv_config.py
  python images_to_video.py

  # Process specific simulation number
  python images_to_video.py --sim 0

  # Process specific images folder (legacy mode)
  python images_to_video.py red_light_violation/simulations/simulation_0/images/
  python images_to_video.py red_light_violation/simulations/simulation_0/images/ output.mp4
  python images_to_video.py red_light_violation/simulations/simulation_0/images/ --fps 30
        """
    )

    parser.add_argument(
        "images_folder",
        nargs="?",
        default=None,
        help="Path to folder containing image_*.png files (optional)"
    )
    parser.add_argument(
        "output_video",
        nargs="?",
        default=None,
        help="Output video path (default: <images_folder>/../simulation_video.mp4)"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=cv_config.DEFAULT_FPS,
        help=f"Frames per second (default: {cv_config.DEFAULT_FPS}, matching CARLA config)"
    )
    parser.add_argument(
        "--sim",
        type=int,
        default=None,
        help="Process specific simulation number from configured scenario (e.g., --sim 0)"
    )

    args = parser.parse_args()

    # Mode 1: Process specific simulation number from config
    if args.sim is not None:
        cv_config.validate_paths()
        simulations_dir = cv_config.get_scenario_simulations_dir()
        sim_folder = simulations_dir / f"simulation_{args.sim}"
        images_folder = sim_folder / "images"

        if not images_folder.exists():
            print(f"Error: Images folder not found: {images_folder}")
            sys.exit(1)

        output_video = sim_folder / f"simulation_{args.sim}.mp4"
        success = create_video_from_images(str(images_folder), str(output_video), args.fps)
        sys.exit(0 if success else 1)

    # Mode 2: Process specific images folder (legacy mode)
    elif args.images_folder is not None:
        success = create_video_from_images(
            args.images_folder,
            args.output_video,
            args.fps
        )
        sys.exit(0 if success else 1)

    # Mode 3: Process all simulations from config
    else:
        success = process_all_simulations()
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
