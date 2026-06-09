import argparse
import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort

# ─── colour palette — one distinct colour per track ID ────────────────────────
PALETTE = [
    (56, 200, 100), (255, 100,  50), ( 50, 150, 255), (255, 220,  30),
    (180,  50, 255), ( 30, 220, 255), (255,  60, 160), (100, 255, 200),
    (255, 165,   0), ( 80,  80, 255),
]

def get_colour(track_id: int):
    return PALETTE[track_id % len(PALETTE)]


def draw_box(frame, x1, y1, x2, y2, track_id, label, conf):
    """Draw a bounding box with a filled label badge."""
    colour = get_colour(track_id)

    # Main rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

    # Label text
    text = f"ID {track_id}  {label} {conf:.0%}"
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness  = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    # Badge background — clipped so it never goes above the frame
    badge_y1 = max(y1 - th - baseline - 6, 0)
    badge_y2 = max(y1, th + baseline + 6)
    cv2.rectangle(frame, (x1, badge_y1), (x1 + tw + 8, badge_y2), colour, -1)
    cv2.putText(frame, text,
                (x1 + 4, badge_y2 - baseline - 2),
                font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)


def iou(boxA, boxB):
    """Compute Intersection-over-Union between two [x1,y1,x2,y2] boxes."""
    xA = max(boxA[0], boxB[0]);  yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]);  yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / (areaA + areaB - inter)


def match_labels(tracked, det_boxes, det_labels, det_confs):
    """
    Match each tracked box back to the closest YOLO detection by IoU,
    so we can show a class label alongside the track ID.
    Returns: dict  track_id -> (label, conf)
    """
    result = {}
    used   = set()
    for trk in tracked:
        tx1, ty1, tx2, ty2, tid = map(int, trk)
        best_iou, best_idx = 0.0, -1
        for i, (dx1, dy1, dx2, dy2) in enumerate(det_boxes):
            if i in used:
                continue
            score = iou([tx1, ty1, tx2, ty2], [dx1, dy1, dx2, dy2])
            if score > best_iou:
                best_iou, best_idx = score, i
        if best_idx >= 0:
            used.add(best_idx)
            result[int(tid)] = (det_labels[best_idx], det_confs[best_idx])
        else:
            result[int(tid)] = ("object", 0.0)
    return result


def parse_args():
    ap = argparse.ArgumentParser(description="Object Detection & Tracking — CodeAlpha Task 4")
    ap.add_argument("--source",  default="0",
                    help="Video source: 0 (webcam) or path to video file")
    ap.add_argument("--model",   default="yolov8n.pt",
                    help="YOLO model weights  (default: yolov8n.pt)")
    ap.add_argument("--conf",    type=float, default=0.40,
                    help="Detection confidence threshold  (default: 0.40)")
    ap.add_argument("--classes", nargs="+", type=int, default=None,
                    help="Filter to specific COCO class IDs, e.g. --classes 0 2 7")
    ap.add_argument("--save",    action="store_true",
                    help="Save annotated output to output.avi")
    ap.add_argument("--no-display", action="store_true",
                    help="Suppress live window (useful for headless servers)")
    return ap.parse_args()


def main():
    args = parse_args()

    # ── Open video source ──────────────────────────────────────────────────────
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {args.source}")
        return

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Source: {args.source}  |  {width}×{height} @ {fps:.1f} fps")

    # ── Load YOLO ──────────────────────────────────────────────────────────────
    print(f"[INFO] Loading model: {args.model} …")
    model = YOLO(args.model)
    print(f"[INFO] Model ready  ({len(model.names)} classes)")

    # ── SORT tracker ──────────────────────────────────────────────────────────
    tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)

    # ── Optional video writer ──────────────────────────────────────────────────
    writer    = None
    save_flag = args.save

    def init_writer():
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        return cv2.VideoWriter("output.avi", fourcc, fps, (width, height))

    if save_flag:
        writer = init_writer()
        print("[INFO] Saving output to output.avi")

    # ── Main loop ─────────────────────────────────────────────────────────────
    paused      = False
    frame_count = 0

    print("\n[CONTROLS]  Q = quit   P = pause/resume   S = toggle save\n")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of stream.")
                break
            frame_count += 1

            # ── YOLO detection ─────────────────────────────────────────────────
            results = model(
                frame,
                verbose=False,
                conf=args.conf,
                classes=args.classes,
            )[0]

            det_boxes  = []
            det_labels = []
            det_confs  = []

            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf  = float(box.conf[0])
                cls   = int(box.cls[0])
                label = model.names[cls]
                det_boxes.append([x1, y1, x2, y2])
                det_labels.append(label)
                det_confs.append(conf)

            # ── SORT update ────────────────────────────────────────────────────
            if det_boxes:
                dets_np = np.array([
                    [*b, c] for b, c in zip(det_boxes, det_confs)
                ], dtype=float)
            else:
                dets_np = np.empty((0, 5))

            tracked = tracker.update(dets_np)

            # ── Match labels to track IDs ──────────────────────────────────────
            label_map = match_labels(tracked, det_boxes, det_labels, det_confs)

            # ── Draw results ───────────────────────────────────────────────────
            for obj in tracked:
                x1, y1, x2, y2, tid = map(int, obj)
                lbl, conf = label_map.get(int(tid), ("object", 0.0))
                draw_box(frame, x1, y1, x2, y2, int(tid), lbl, conf)

            # ── HUD overlay ────────────────────────────────────────────────────
            obj_count = len(tracked)
            hud = (f"Frame {frame_count}   "
                   f"Objects: {obj_count}   "
                   f"Conf >= {args.conf:.0%}   "
                   f"{'[SAVING]' if save_flag else ''}")
            cv2.rectangle(frame, (0, 0), (len(hud) * 9 + 10, 24), (0, 0, 0), -1)
            cv2.putText(frame, hud, (6, 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

            if save_flag:
                if writer is None:
                    writer = init_writer()
                writer.write(frame)

        # ── Show window ────────────────────────────────────────────────────────
        if not args.no_display:
            cv2.imshow("Object Detection & Tracking  —  CodeAlpha Task 4", frame)

        # ── Key handling ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[INFO] Quit.")
            break
        elif key == ord("p"):
            paused = not paused
            print(f"[INFO] {'Paused' if paused else 'Resumed'}")
        elif key == ord("s"):
            save_flag = not save_flag
            if save_flag:
                writer = init_writer()
                print("[INFO] Started saving to output.avi")
            else:
                if writer:
                    writer.release()
                    writer = None
                print("[INFO] Stopped saving")

    # ── Cleanup ────────────────────────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Done. Processed {frame_count} frames.")


if __name__ == "__main__":
    main()
