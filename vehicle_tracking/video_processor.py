"""End-to-end video chunking (10s clips), ETA progress, tracking, and MP4 export."""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
import cv2
import torch

from config import PipelineConfig
from detector import SmallVehicleDetector
from tracker import CustomMultiObjectTracker
from utils.visualization import draw_tracks


def _format_duration(seconds: float) -> str:
    """Format seconds into a human-readable Xm Ys or Xs string."""
    seconds = max(0, int(round(seconds)))
    mins, secs = divmod(seconds, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


class VideoProcessor:
    """Splits input video into N-second clips, tracks each clip with live ETA, and merges results."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.detector = SmallVehicleDetector(cfg.detector, cfg.roi, cfg.tiling)

    def _split_into_clips(
        self,
        input_path: Path,
        clips_dir: Path,
        clip_duration_sec: float,
    ) -> Tuple[List[Path], int, int, float, int]:
        """Chop input video into sequential clips of `clip_duration_sec` seconds."""
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open input video: {input_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 10.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frames_per_clip = max(1, int(round(clip_duration_sec * fps))) if clip_duration_sec > 0 else total_frames
        clips_dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        clip_paths: List[Path] = []
        clip_idx = 0
        frame_in_clip = 0
        writer = None

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if writer is None or frame_in_clip >= frames_per_clip:
                    if writer is not None:
                        writer.release()
                    clip_idx += 1
                    frame_in_clip = 0
                    clip_path = clips_dir / f"input_clip_{clip_idx:02d}.mp4"
                    writer = cv2.VideoWriter(str(clip_path), fourcc, fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError(f"Failed to create clip writer: {clip_path}")
                    clip_paths.append(clip_path)

                writer.write(frame)
                frame_in_clip += 1
        finally:
            if writer is not None:
                writer.release()
            cap.release()

        return clip_paths, width, height, fps, total_frames

    def _process_single_clip(
        self,
        clip_path: Path,
        out_clip_path: Path,
        clip_idx: int,
        num_clips: int,
        global_frames_done: int,
        total_frames: int,
        global_start_time: float,
        combined_writer: cv2.VideoWriter,
    ) -> Dict[str, Any]:
        """Run detection and custom tracking on a single clip and report live ETA."""
        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open clip: {clip_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 10.0
        clip_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        clip_writer = cv2.VideoWriter(str(out_clip_path), fourcc, fps, (width, height))
        if not clip_writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open clip output writer: {out_clip_path}")

        tracker = CustomMultiObjectTracker(self.cfg.tracker, self.cfg.motion_filter)
        clip_detections = 0
        frame_idx = 0
        compute_time = 0.0
        clip_start = time.perf_counter()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                global_done_now = global_frames_done + frame_idx

                t0 = time.perf_counter()
                boxes, scores, class_ids = self.detector.detect(frame)
                clip_detections += len(boxes)
                tracks = tracker.update(boxes, scores, class_ids, (height, width))
                t1 = time.perf_counter()
                compute_time += (t1 - t0)

                elapsed_global = max(1e-6, time.perf_counter() - global_start_time)
                elapsed_clip = max(1e-6, time.perf_counter() - clip_start)
                global_fps = global_done_now / elapsed_global
                clip_fps = frame_idx / elapsed_clip

                eta_clip = (clip_frames - frame_idx) / max(1e-6, clip_fps)
                eta_total = (total_frames - global_done_now) / max(1e-6, global_fps)

                counts = tracker.get_counts()
                hud_stats = {
                    "frame_idx": global_done_now,
                    "total_frames": total_frames,
                    "active_tracks": counts["active_tracks"],
                    "lost_tracks": counts["lost_tracks"],
                    "total_confirmed": counts["total_confirmed"],
                    "fps": global_fps,
                }

                annotated = draw_tracks(
                    frame=frame,
                    tracks=tracks,
                    vis_cfg=self.cfg.visualization,
                    roi_polygon=self.cfg.roi.polygon if self.cfg.roi.enabled else None,
                    hud_stats=hud_stats,
                )
                clip_writer.write(annotated)
                combined_writer.write(annotated)

                pct = 100.0 * global_done_now / max(1, total_frames)
                print(
                    f"\r[Clip {clip_idx}/{num_clips}] Frame {frame_idx}/{clip_frames} "
                    f"({pct:5.1f}% overall) | {global_fps:.2f} FPS | "
                    f"Clip ETA: {_format_duration(eta_clip)} | Total ETA: {_format_duration(eta_total)}   ",
                    end="",
                    flush=True,
                )
        finally:
            cap.release()
            clip_writer.release()

        print()
        final_counts = tracker.get_counts()
        clip_wall = max(1e-6, time.perf_counter() - clip_start)
        return {
            "clip_index": clip_idx,
            "input_clip": str(clip_path),
            "output_clip": str(out_clip_path),
            "frames": frame_idx,
            "detections": clip_detections,
            "confirmed_moving_vehicles": final_counts["total_confirmed"],
            "unique_tentative_tracks": final_counts["total_created_tentative"],
            "wall_time_sec": round(clip_wall, 2),
            "compute_time_sec": round(compute_time, 2),
            "fps": round(frame_idx / clip_wall, 2),
        }

    def run(self) -> Dict[str, Any]:
        """Chop video into 10-second clips, process all clips with ETA, and return totals."""
        input_path = Path(self.cfg.input_video)
        if not input_path.exists():
            raise FileNotFoundError(f"Input video not found: {input_path}")

        clips_dir = Path(self.cfg.clips_dir)
        print(f"Splitting {input_path.name} into {self.cfg.clip_duration_sec:.0f}s clips...")
        clip_paths, width, height, fps, total_frames = self._split_into_clips(
            input_path, clips_dir, self.cfg.clip_duration_sec
        )
        num_clips = len(clip_paths)
        print(f"Created {num_clips} clips ({total_frames} total frames at {fps:.1f} FPS, {width}x{height}).")

        output_path = Path(self.cfg.output_video)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        combined_writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not combined_writer.isOpened():
            raise RuntimeError(f"Failed to open combined VideoWriter for: {output_path}")

        clip_summaries: List[Dict[str, Any]] = []
        global_frames_done = 0
        global_start = time.perf_counter()

        try:
            for idx, clip_path in enumerate(clip_paths, start=1):
                out_clip_path = clips_dir / f"tracked_clip_{idx:02d}.mp4"
                summary = self._process_single_clip(
                    clip_path=clip_path,
                    out_clip_path=out_clip_path,
                    clip_idx=idx,
                    num_clips=num_clips,
                    global_frames_done=global_frames_done,
                    total_frames=total_frames,
                    global_start_time=global_start,
                    combined_writer=combined_writer,
                )
                clip_summaries.append(summary)
                global_frames_done += summary["frames"]
                print(
                    f"  -> Clip {idx}/{num_clips} done in {_format_duration(summary['wall_time_sec'])}: "
                    f"{summary['confirmed_moving_vehicles']} moving vehicles confirmed "
                    f"({summary['detections']} raw detections)."
                )
        finally:
            combined_writer.release()

        total_wall_sec = max(1e-6, time.perf_counter() - global_start)
        total_compute_sec = sum(c["compute_time_sec"] for c in clip_summaries)
        total_detections = sum(c["detections"] for c in clip_summaries)
        total_confirmed = sum(c["confirmed_moving_vehicles"] for c in clip_summaries)
        total_tentative = sum(c["unique_tentative_tracks"] for c in clip_summaries)

        gpu_name = (
            torch.cuda.get_device_name(0)
            if self.detector.device.startswith("cuda") and torch.cuda.is_available()
            else "CPU"
        )

        stats: Dict[str, Any] = {
            "input_video": str(input_path),
            "output_video": str(output_path),
            "clips_dir": str(clips_dir),
            "clip_duration_sec": self.cfg.clip_duration_sec,
            "num_clips": num_clips,
            "resolution": f"{width}x{height}",
            "video_fps": fps,
            "frames_processed": global_frames_done,
            "total_detections": total_detections,
            "total_unique_tentative_tracks": total_tentative,
            "total_confirmed_moving_vehicles_across_clips": total_confirmed,
            "total_wall_time_sec": round(total_wall_sec, 2),
            "end_to_end_fps": round(global_frames_done / total_wall_sec, 2),
            "inference_plus_tracking_fps": round(global_frames_done / max(1e-6, total_compute_sec), 2),
            "device": self.detector.device,
            "hardware": gpu_name,
            "detector_model": self.cfg.detector.model_path,
            "per_clip_results": clip_summaries,
        }

        stats_path = Path(self.cfg.stats_json)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        return stats
