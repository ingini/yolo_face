#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
YOLO‑Face detection을 수행하고, 결과를 MLflow에 로깅하는 스크립트
- 입력: data_dir (jpg/png 이미지 디렉터리)
- 출력: output_dir 에
   * annotated_*.jpg (얼굴 박스가 그려진 이미지)
   * detections_*.json (YOLO 가공 포맷)
   * summary.csv (이미지별 얼굴 개수 요약)
- MLflow에 로깅:
   * metrics      : total_images, total_faces, avg_faces_per_image
   * artifacts    : 전체 output_dir (zip 압축 자동)
"""

import argparse
import json
import os
import pathlib
import sys
from datetime import datetime
from typing import List, Dict

import cv2
import mlflow
import pandas as pd
import tqdm
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO‑Face detection with MLflow")
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Directory that contains the source images (*.jpg, *.png).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where detection results will be saved.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.30,
        help="Confidence threshold for detections.",
    )
    parser.add_argument(
        "--iou_thresh",
        type=float,
        default=0.45,
        help="IoU threshold for NMS.",
    )
    parser.add_argument(
        "--max_det",
        type=int,
        default=500,
        help="Maximum number of detections per image.",
    )
    return parser.parse_args()


def make_output_dirs(base_dir: pathlib.Path) -> pathlib.Path:
    """output_dir 및 하위 폴더를 만든다."""
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "annotated").mkdir(exist_ok=True)
    (base_dir / "json").mkdir(exist_ok=True)
    return base_dir


def load_image_paths(data_dir: pathlib.Path) -> List[pathlib.Path]:
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return [
        p
        for p in data_dir.rglob("*")
        if p.suffix.lower() in img_exts and p.is_file()
    ]


def save_annotated_image(
    img: "np.ndarray", results, out_path: pathlib.Path
) -> None:
    """YOLO 결과를 이미지에 그려서 저장."""
    # results[0] 은 첫 번째 (그리고 유일한) 이미지에 대한 Boxes 객체
    annotated = results[0].plot()  # BGR 포맷, matplotlib이 아닌 OpenCV 형식
    cv2.imwrite(str(out_path), annotated)


def format_detection_to_json(
    results,
) -> List[Dict]:
    """
    YOLO 객체를 JSON 리스트 형태로 변환.
    반환 포맷 예시:
    [
        {"class": "face", "confidence": 0.93, "bbox": [x1, y1, x2, y2]},
        ...
    ]
    """
    detections = []
    for box in results[0].boxes:
        cls_id = int(box.cls.item())
        # YOLO‑Face 모델에서는 class id 0이 "face" 이다.
        detections.append(
            {
                "class": "face" if cls_id == 0 else f"class_{cls_id}",
                "confidence": float(box.conf.item()),
                "bbox": [
                    float(box.xyxy[0].item()),
                    float(box.xyxy[1].item()),
                    float(box.xyxy[2].item()),
                    float(box.xyxy[3].item()),
                ],
            }
        )
    return detections


def main():
    args = parse_args()

    data_dir = pathlib.Path(args.data_dir).resolve()
    output_dir = pathlib.Path(args.output_dir).resolve()
    make_output_dirs(output_dir)

    # YOLO‑Face 사전학습 모델 로드 (ultralytics 공식 모델)
    # 최신 모델은 "yolo-face.pt" 혹은 "face.pt" 로 제공됩니다.
    # 여기서는 인터넷에서 자동 다운로드되는 "yolo-face.pt" 를 사용합니다.
    model = YOLO("yolo-face.pt")  # 첫 실행 시 자동 다운로드

    # 모델 파라미터 적용
    model.fuse()            # (선택) 추론 속도 향상
    model.overrides["conf"] = args.confidence
    model.overrides["iou"] = args.iou_thresh
    model.overrides["max_det"] = args.max_det

    image_paths = load_image_paths(data_dir)
    if not image_paths:
        print(f"[WARN] No image files found in {data_dir}", file=sys.stderr)
        sys.exit(1)

    # 메트릭 누적 변수
    total_faces = 0
    per_image_counts = []

    # tqdm 진행바
    for img_path in tqdm.tqdm(image_paths, desc="Detecting faces"):
        # 1) 이미지 로드 (BGR)
        img = cv2.imread(str(img_path))
        if img is None:
            tqdm.tqdm.write(f"[WARN] Failed to read {img_path}")
            continue

        # 2) 탐지 수행
        results = model(img, verbose=False)  # results는 list[Results]

        # 3) 검출 결과 저장 (JSON)
        detections = format_detection_to_json(results)
        json_path = output_dir / "json" / f"detections_{img_path.stem}.json"
        json_path.write_text(json.dumps(detections, indent=2), encoding="utf-8")

        # 4) 이미지에 박스 그려서 저장
        annotated_path = output_dir / "annotated" / f"annotated_{img_path.name}"
        save_annotated_image(img, results, annotated_path)

        # 5) 메트릭 업데이트
        face_cnt = len(detections)
        total_faces += face_cnt
        per_image_counts.append({"image": img_path.name, "face_cnt": face_cnt})

    # 6) CSV 요약 파일 저장
    df_summary = pd.DataFrame(per_image_counts)
    df_summary.to_csv(output_dir / "summary.csv", index=False)

    # 7) MLflow 로깅
    total_images = len(image_paths)
    avg_faces = total_faces / total_images if total_images else 0.0

    mlflow.log_metric("total_images", total_images)
    mlflow.log_metric("total_faces", total_faces)
    mlflow.log_metric("avg_faces_per_image", avg_faces)

    # 전체 output_dir을 artifact 로 로깅 (MLflow는 디렉터리를 zip 형태로 저장)
    mlflow.log_artifacts(str(output_dir), artifact_path="yolo_face_output")

    # 실행 종료 로그
    print("\n=== YOLO‑Face detection finished ===")
    print(f"Processed images   : {total_images}")
    print(f"Detected faces     : {total_faces}")
    print(f"Avg faces / image  : {avg_faces:.2f}")
    print(f"Results stored in  : {output_dir}")

if __name__ == "__main__":
    # 직접 실행 시에도 MLflow를 사용하도록 자동 감싸기
    # (MLflow가 실행 중이면 현재 run이 자동으로 연결됨)
    with mlflow.start_run(run_name=f"yolo-face-{datetime.now():%Y%m%d-%H%M%S}"):
        main()