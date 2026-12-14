import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


SUPPORTED_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]


def find_images(input_dir: Path, serials=None):
    if serials is None or len(serials) == 0:
        files = []
        for ext in SUPPORTED_EXTS:
            files.extend(sorted(input_dir.glob(f"*{ext}")))
        return sorted(files)

    image_paths = []
    for serial in serials:
        found = None
        for ext in SUPPORTED_EXTS:
            p = input_dir / f"{serial}{ext}"
            if p.exists():
                found = p
                break
        if found is None:
            raise FileNotFoundError(f"Image not found for serial {serial} in {input_dir}")
        image_paths.append(found)
    return image_paths


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def build_sam2_predictor(sam2_repo: Path, model_cfg: str, checkpoint: Path, device: str):
    sys.path.insert(0, str(sam2_repo))

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    sam2_model = build_sam2(model_cfg, str(checkpoint), device=device)
    predictor = SAM2ImagePredictor(sam2_model)
    return predictor


def save_object_result(
    image_path: Path,
    image_bgr: np.ndarray,
    mask: np.ndarray,
    overlay_bgr: np.ndarray,
    out_root: Path,
    project: str,
    object_index: int,
    click_parts,
    score,
):
    stem = image_path.stem
    object_name = f"{stem}_object_{object_index:03d}"

    transparent_root = out_root / project / "transparent"
    binary_mask_dir = transparent_root / "masks_binary"
    object_transparent_dir = transparent_root / "mask_object_transparent"
    overlay_dir = transparent_root / "overlays"
    click_dir = transparent_root / "click_logs"

    ensure_dir(binary_mask_dir)
    ensure_dir(object_transparent_dir)
    ensure_dir(overlay_dir)
    ensure_dir(click_dir)

    binary_mask = mask.astype(np.uint8) * 255
    mask_bool = binary_mask > 0

    # Keep the original image size and colors; only alpha changes outside the object.
    object_transparent = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2BGRA)
    alpha = np.zeros(binary_mask.shape, dtype=np.uint8)
    alpha[mask_bool] = 255
    object_transparent[:, :, 3] = alpha

    binary_mask_path = binary_mask_dir / f"{object_name}.png"
    object_transparent_path = object_transparent_dir / f"{object_name}.png"
    overlay_path = overlay_dir / f"{object_name}.png"
    click_path = click_dir / f"{object_name}.json"

    cv2.imwrite(str(binary_mask_path), binary_mask)
    cv2.imwrite(str(object_transparent_path), object_transparent)
    cv2.imwrite(str(overlay_path), overlay_bgr)

    click_info = {
        "image_name": image_path.name,
        "object_index": object_index,
        "object_name": object_name,
        "score": score,
        "click_parts": click_parts,
    }

    with click_path.open("w", encoding="utf-8") as f:
        json.dump(click_info, f, indent=2, ensure_ascii=False)

    print(f"[SAVE] object #{object_index:03d}")
    print(f"[SAVE] binary mask        : {binary_mask_path}")
    print(f"[SAVE] transparent object : {object_transparent_path}")
    print(f"[SAVE] overlay            : {overlay_path}")
    print(f"[SAVE] click log          : {click_path}")


class MultiObjectClickMaskApp:
    def __init__(
        self,
        predictor,
        image_path: Path,
        image_bgr: np.ndarray,
        out_root: Path,
        project: str,
    ):
        self.predictor = predictor
        self.image_path = image_path
        self.image_bgr = image_bgr
        self.image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        self.out_root = out_root
        self.project = project

        self.points = []
        self.labels = []
        self.current_mask = None
        self.current_score = None
        self.object_mask = None
        self.object_click_parts = []
        self.object_scores = []
        self.saved_masks = []
        self.object_index = 1

        self.window_name = f"SAM2 Multi Object Mask - {image_path.name}"
        self.predictor.set_image(self.image_rgb)

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append([x, y])
            self.labels.append(1)
            self.update_mask()

        elif event == cv2.EVENT_RBUTTONDOWN:
            self.points.append([x, y])
            self.labels.append(0)
            self.update_mask()

    def update_mask(self):
        if len(self.points) == 0:
            self.current_mask = None
            self.current_score = None
            return

        point_coords = np.array(self.points, dtype=np.float32)
        point_labels = np.array(self.labels, dtype=np.int32)

        masks, scores, logits = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
        )

        best_idx = int(np.argmax(scores))
        self.current_mask = masks[best_idx]
        self.current_score = float(scores[best_idx])

    def reset_current_object(self):
        self.points = []
        self.labels = []
        self.current_mask = None
        self.current_score = None

    def clear_accumulated_object(self):
        self.reset_current_object()
        self.object_mask = None
        self.object_click_parts = []
        self.object_scores = []

    def undo_last(self):
        if len(self.points) > 0:
            self.points.pop()
            self.labels.pop()
            self.update_mask()

    def get_overlay(self):
        vis = self.image_bgr.copy()

        for saved_mask in self.saved_masks:
            mask_u8 = saved_mask.astype(np.uint8) * 255
            color_mask = np.zeros_like(vis)
            color_mask[:, :, 0] = mask_u8
            vis = cv2.addWeighted(vis, 1.0, color_mask, 0.18, 0)

        if self.object_mask is not None:
            mask_u8 = self.object_mask.astype(np.uint8) * 255
            color_mask = np.zeros_like(vis)
            color_mask[:, :, 0] = mask_u8
            color_mask[:, :, 1] = mask_u8
            vis = cv2.addWeighted(vis, 1.0, color_mask, 0.28, 0)

        if self.current_mask is not None:
            mask_u8 = self.current_mask.astype(np.uint8) * 255
            color_mask = np.zeros_like(vis)
            color_mask[:, :, 1] = mask_u8
            vis = cv2.addWeighted(vis, 1.0, color_mask, 0.35, 0)

        for (x, y), label in zip(self.points, self.labels):
            if label == 1:
                color = (0, 255, 0)
                text = "+"
            else:
                color = (0, 0, 255)
                text = "-"

            cv2.circle(vis, (int(x), int(y)), 6, color, -1)
            cv2.circle(vis, (int(x), int(y)), 9, (255, 255, 255), 1)
            cv2.putText(
                vis,
                text,
                (int(x) + 8, int(y) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        info_lines = [
            "Left click : positive point (target object)",
            "Right click: negative point (background / other object)",
            "a : add current mask to this object",
            "d : subtract current mask from this object",
            "s : save accumulated object and continue",
            "l : last object in this image / next image",
            "u : undo last point",
            "r : reset current points",
            "c : clear accumulated object",
            "n : skip this image",
            "q or ESC : quit",
            f"next object = {self.object_index:03d}",
            f"saved objects = {len(self.saved_masks)}",
            f"edit steps = {len(self.object_click_parts)}",
            f"points = {len(self.points)}",
        ]

        if self.current_score is not None:
            info_lines.append(f"score = {self.current_score:.4f}")

        y0 = 25
        for i, line in enumerate(info_lines):
            y = y0 + i * 24
            cv2.putText(
                vis,
                line,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                line,
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (30, 30, 30),
                1,
                cv2.LINE_AA,
            )

        return vis

    def add_current_mask_to_object(self):
        if self.current_mask is None:
            print("[WARN] No mask yet. Add at least one positive point before adding.")
            return False

        current_bool = self.current_mask.astype(bool)
        if self.object_mask is None:
            self.object_mask = current_bool.copy()
        else:
            self.object_mask = np.logical_or(self.object_mask, current_bool)

        self.object_click_parts.append(
            {
                "action": "add",
                "points": [point[:] for point in self.points],
                "labels": list(self.labels),
                "score": self.current_score,
            }
        )
        self.object_scores.append(self.current_score)
        print(f"[ADD] object #{self.object_index:03d}: parts = {len(self.object_click_parts)}")
        self.reset_current_object()
        return True

    def subtract_current_mask_from_object(self):
        if self.object_mask is None:
            print("[WARN] No accumulated object mask yet. Add a mask with A before subtracting.")
            return False

        if self.current_mask is None:
            print("[WARN] No mask yet. Add at least one positive point before subtracting.")
            return False

        current_bool = self.current_mask.astype(bool)
        self.object_mask = np.logical_and(self.object_mask, np.logical_not(current_bool))
        self.object_click_parts.append(
            {
                "action": "subtract",
                "points": [point[:] for point in self.points],
                "labels": list(self.labels),
                "score": self.current_score,
            }
        )
        print(f"[SUBTRACT] object #{self.object_index:03d}: parts = {len(self.object_click_parts)}")
        self.reset_current_object()
        return True

    def save_current_object(self):
        if self.current_mask is not None:
            self.add_current_mask_to_object()

        if self.object_mask is None:
            print("[WARN] No accumulated object mask yet. Add a mask with A before saving.")
            return

        overlay = self.get_overlay()
        score = max(self.object_scores) if len(self.object_scores) > 0 else None
        save_object_result(
            image_path=self.image_path,
            image_bgr=self.image_bgr,
            mask=self.object_mask,
            overlay_bgr=overlay,
            out_root=self.out_root,
            project=self.project,
            object_index=self.object_index,
            click_parts=self.object_click_parts,
            score=score,
        )

        self.saved_masks.append(self.object_mask.copy())
        self.object_index += 1
        self.clear_accumulated_object()

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)

        while True:
            vis = self.get_overlay()
            cv2.imshow(self.window_name, vis)
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("u"), ord("U")):
                self.undo_last()

            elif key in (ord("r"), ord("R")):
                self.reset_current_object()

            elif key in (ord("c"), ord("C")):
                self.clear_accumulated_object()

            elif key in (ord("a"), ord("A")):
                self.add_current_mask_to_object()

            elif key in (ord("d"), ord("D")):
                self.subtract_current_mask_from_object()

            elif key in (ord("s"), ord("S")):
                self.save_current_object()

            elif key in (ord("l"), ord("L")):
                cv2.destroyWindow(self.window_name)
                return "last"

            elif key in (ord("n"), ord("N")):
                cv2.destroyWindow(self.window_name)
                return "skip"

            elif key in (ord("q"), ord("Q")) or key == 27:
                cv2.destroyWindow(self.window_name)
                return "quit"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project",
        required=True,
        help="Project folder name under input_root, e.g. demo",
    )

    parser.add_argument(
        "--output_project",
        default=None,
        help="Output project folder name. Default: same as --project",
    )

    parser.add_argument(
        "--serials",
        nargs="*",
        default=None,
        help="Specific image serials to process, e.g. 001",
    )

    parser.add_argument(
        "--input_root",
        default=None,
        help="Root input folder. Example: avi/output",
    )

    parser.add_argument(
        "--output_root",
        default=None,
        help="Root output folder. Default: <script_dir>\\output_click_multi",
    )

    parser.add_argument(
        "--sam2_repo",
        default=None,
        help="Path to SAM2 repository. Default: <script_dir>\\sam2",
    )

    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to checkpoint .pt file",
    )

    parser.add_argument(
        "--model_cfg",
        default="configs/sam2.1/sam2.1_hiera_l.yaml",
        help="SAM2 config path string",
    )

    parser.add_argument(
        "--device",
        default="cuda",
        help="cuda or cpu",
    )

    args = parser.parse_args()

    output_project = args.output_project if args.output_project else args.project

    script_dir = Path(__file__).resolve().parent

    input_root = Path(args.input_root) if args.input_root else script_dir / "input"
    output_root = Path(args.output_root) if args.output_root else script_dir / "output_click_multi"
    sam2_repo = Path(args.sam2_repo) if args.sam2_repo else script_dir / "sam2"
    checkpoint = Path(args.checkpoint) if args.checkpoint else sam2_repo / "checkpoints" / "sam2.1_hiera_large.pt"

    input_dir = input_root / args.project
    if not input_dir.exists():
        raise FileNotFoundError(f"Input project folder not found: {input_dir}")

    if not sam2_repo.exists():
        raise FileNotFoundError(f"SAM2 repo not found: {sam2_repo}")

    if not checkpoint.exists():
        raise FileNotFoundError(f"SAM2 checkpoint not found: {checkpoint}")

    ensure_dir(output_root / output_project)

    image_paths = find_images(input_dir, serials=args.serials)
    if len(image_paths) == 0:
        raise RuntimeError(f"No images found in {input_dir}")

    print("===================================")
    print(f"Project     : {args.project}")
    print(f"Input dir   : {input_dir}")
    print(f"Output dir  : {output_root / output_project}")
    print(f"SAM2 repo   : {sam2_repo}")
    print(f"Checkpoint  : {checkpoint}")
    print(f"Model cfg   : {args.model_cfg}")
    print(f"Device      : {args.device}")
    print(f"Num images  : {len(image_paths)}")
    print("===================================")

    predictor = build_sam2_predictor(
        sam2_repo=sam2_repo,
        model_cfg=args.model_cfg,
        checkpoint=checkpoint,
        device=args.device,
    )

    for idx, image_path in enumerate(image_paths, start=1):
        print()
        print(f"[{idx}/{len(image_paths)}] Processing: {image_path.name}")

        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            print(f"[SKIP] Could not read image: {image_path}")
            continue

        h, w = image_bgr.shape[:2]
        print(f"[INFO] image size: {w}x{h}")

        app = MultiObjectClickMaskApp(
            predictor=predictor,
            image_path=image_path,
            image_bgr=image_bgr,
            out_root=output_root,
            project=output_project,
        )
        action = app.run()

        if action == "last":
            print(f"[DONE] {image_path.name}: saved objects = {len(app.saved_masks)}")

        elif action == "skip":
            print(f"[SKIP] {image_path.name}")

        elif action == "quit":
            print("[QUIT] User terminated.")
            break

    print("\nDone.")


if __name__ == "__main__":
    main()
