"""CLI entry point for the small-vehicle detection and tracking pipeline."""

import argparse
import json

from config import PipelineConfig
from video_processor import VideoProcessor


def parse_args() -> argparse.Namespace:
    """Parse command-line overrides for input, output, model, and thresholds."""
    defaults = PipelineConfig()
    parser = argparse.ArgumentParser(
        description="Small Vehicle Detection & Custom Multi-Object Tracking Pipeline"
    )
    parser.add_argument("--input", type=str, default=defaults.input_video, help="Path to input MP4")
    parser.add_argument("--output", type=str, default=defaults.output_video, help="Path to output MP4")
    parser.add_argument("--stats", type=str, default=defaults.stats_json, help="Path to stats JSON")
    parser.add_argument("--model", type=str, default=defaults.detector.model_path, help="YOLO model weights")
    parser.add_argument("--conf", type=float, default=defaults.detector.conf_threshold, help="Detection confidence")
    parser.add_argument("--clip-seconds", type=float, default=defaults.clip_duration_sec, help="Clip chunk duration in seconds (0 = no split)")
    parser.add_argument("--device", type=str, default=defaults.detector.device, help="auto, cuda, or cpu")
    parser.add_argument("--no-roi", action="store_true", help="Disable ROI polygon filtering")
    parser.add_argument("--no-tiling", action="store_true", help="Disable overlapping ROI tiling")
    parser.add_argument("--show-tentative", action="store_true", help="Render unconfirmed tentative tracks")
    return parser.parse_args()


def main() -> None:
    """Configure and execute the tracking pipeline."""
    args = parse_args()
    cfg = PipelineConfig()
    cfg.input_video = args.input
    cfg.output_video = args.output
    cfg.stats_json = args.stats
    cfg.detector.model_path = args.model
    cfg.detector.conf_threshold = args.conf
    cfg.clip_duration_sec = args.clip_seconds
    cfg.detector.device = args.device
    cfg.roi.enabled = not args.no_roi
    cfg.tiling.enabled = not args.no_tiling
    cfg.visualization.show_tentative = args.show_tentative

    processor = VideoProcessor(cfg)
    stats = processor.run()
    print("\n=== Tracking Run Summary ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
