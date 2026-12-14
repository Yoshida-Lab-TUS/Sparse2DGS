from pathlib import Path
import argparse
import cv2


def find_avi(input_dir: Path, serial: str) -> Path:
    candidates = [
        input_dir / f"{serial}.avi",
        input_dir / f"{serial}.AVI",
        input_dir / serial,  # 拡張子が見えない/付いていない場合用
    ]

    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(f"AVI not found for serial {serial}: {input_dir}")


def extract_one_frame(video_path: Path, output_path: Path, frame_index: int, overwrite: bool):
    if output_path.exists() and not overwrite:
        print(f"[SKIP] already exists: {output_path}")
        return

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[INFO] {video_path.name}: frames={total_frames}, size={width}x{height}")

    if total_frames > 0 and frame_index >= total_frames:
        cap.release()
        raise RuntimeError(
            f"frame_index={frame_index} is out of range for {video_path.name}. "
            f"Total frames: {total_frames}"
        )

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), frame)

    h, w = frame.shape[:2]
    print(f"[OK] {video_path.name} -> {output_path.name}  size={w}x{h}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project",
        required=True,
        help="Project folder name, e.g. demo",
    )

    parser.add_argument(
        "--frame_index",
        type=int,
        default=0,
        help="Frame number to extract from each AVI.",
    )

    parser.add_argument(
        "--serials",
        nargs="+",
        default=None,
        help="Camera serials to process. If omitted, all AVI files in the project input folder are used.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing PNG files.",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent

    input_dir = script_dir / "input" / args.project
    output_dir = script_dir / "output" / args.project

    if not input_dir.exists():
        raise FileNotFoundError(f"Input project folder does not exist: {input_dir}")

    if args.serials is None:
        avi_files = sorted(list(input_dir.glob("*.avi")) + list(input_dir.glob("*.AVI")))

        if len(avi_files) == 0:
            raise RuntimeError(f"No AVI files found in: {input_dir}")

        serials = [p.stem for p in avi_files]
    else:
        serials = [str(s) for s in args.serials]

    print(f"Project    : {args.project}")
    print(f"Input dir  : {input_dir}")
    print(f"Output dir : {output_dir}")
    print(f"Frame index: {args.frame_index}")
    print(f"Serials    : {serials}")
    print()

    for serial in serials:
        video_path = find_avi(input_dir, serial)
        output_path = output_dir / f"{serial}.png"

        extract_one_frame(
            video_path=video_path,
            output_path=output_path,
            frame_index=args.frame_index,
            overwrite=args.overwrite,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
