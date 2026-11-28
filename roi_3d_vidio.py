
import csv
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
from sklearn.cluster import DBSCAN

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# 1. 설정
# =====================================================

BASE = Path(__file__).resolve().parent
BAG_PATH = BASE / "capture.db3"

OUT = BASE / "output" / "roi_3d_video"
OUT.mkdir(parents=True, exist_ok=True)

FRAME_STEP = 1
MAX_FRAMES = 450
VIDEO_FPS = 15.0

X_RANGE = (-0.22, 0.22)
Y_RANGE = (-0.28, 0.20)
Z_RANGE = (0.25, 1.05)

VOXEL_SIZE = 0.010
DBSCAN_EPS = 0.030
DBSCAN_MIN_SAMPLES = 4

SLICE_HEIGHT = 0.010
MIN_SLICE_POINTS = 12
NECK_REDUCTION_RATIO = 0.15
NECK_MIN_REDUCTION = 0.015

HEAD_CX = 0.50
HEAD_CY = 0.40
SEARCH_RX = 0.28
SEARCH_RY = 0.36

SAVE_FRAMES = {0, 50, 100, 150, 200, 250, 300, 350}


# =====================================================
# 2. 기본 함수
# =====================================================

def save_png(name, img):
    ok, data = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    data.tofile(str(OUT / name))


def make_ellipse(h, w, cx, cy, rx, ry):
    mask = np.zeros((h, w), np.uint8)

    cv2.ellipse(
        mask,
        (int(cx * w), int(cy * h)),
        (int(rx * w), int(ry * h)),
        0, 0, 360, 255, -1
    )

    return mask


def depth_to_xyz(raw, intr, scale):
    h, w = raw.shape

    v, u = np.indices((h, w))

    z = raw.astype(np.float32) * scale
    x = (u - intr.ppx) * z / intr.fx
    y = (v - intr.ppy) * z / intr.fy

    return np.stack(
        (x, y, z), axis=-1
    ).astype(np.float32)


# =====================================================
# 3. 3D Spatial Cropping
# =====================================================

def make_spatial_mask(xyz, search):
    x = xyz[:, :, 0]
    y = xyz[:, :, 1]
    z = xyz[:, :, 2]

    return (
        (x >= X_RANGE[0]) & (x <= X_RANGE[1])
        & (y >= Y_RANGE[0]) & (y <= Y_RANGE[1])
        & (z >= Z_RANGE[0]) & (z <= Z_RANGE[1])
        & (search > 0)
    )


# =====================================================
# 4. DBSCAN
# =====================================================

def cluster_head(xyz, spatial):
    h, w = spatial.shape

    result = np.zeros((h, w), np.uint8)

    points = xyz[spatial]

    if len(points) < 100:
        return result, 0

    voxels = np.floor(
        points / VOXEL_SIZE
    ).astype(np.int32)

    unique_voxels, inverse = np.unique(
        voxels,
        axis=0,
        return_inverse=True
    )

    if len(unique_voxels) < 20:
        return result, 0

    voxel_xyz = (
        unique_voxels.astype(np.float32) + 0.5
    ) * VOXEL_SIZE

    labels = DBSCAN(
        eps=DBSCAN_EPS,
        min_samples=DBSCAN_MIN_SAMPLES,
        n_jobs=-1
    ).fit_predict(voxel_xyz)

    pixel_labels = labels[inverse]

    ys, xs = np.where(spatial)

    ids = np.unique(
        pixel_labels[pixel_labels >= 0]
    )

    best_id = -1
    best_score = -np.inf

    for cid in ids:
        selected = pixel_labels == cid
        count = int(np.count_nonzero(selected))

        if count < 80:
            continue

        cx = np.median(xs[selected])
        cy = np.median(ys[selected])
        cz = np.median(points[selected, 2])

        distance = np.hypot(
            (cx - w * HEAD_CX) / w,
            (cy - h * HEAD_CY) / h
        )

        score = (
            np.log1p(count)
            - 18.0 * distance
            - 2.0 * cz
        )

        if score > best_score:
            best_score = score
            best_id = cid

    if best_id >= 0:
        chosen = pixel_labels == best_id
        result[ys[chosen], xs[chosen]] = 255

    return result, len(ids)


# =====================================================
# 5. 개선된 목 경계 검출
# =====================================================

def find_neck_boundary(xyz, cluster):
    points = xyz[cluster > 0]

    if len(points) < 250:
        return None, np.array([]), np.array([])

    x = points[:, 0]
    y = points[:, 1]

    ymin = float(np.percentile(y, 2))
    ymax = float(np.percentile(y, 98))

    if ymax - ymin < 0.10:
        return None, np.array([]), np.array([])

    edges = np.arange(
        ymin,
        ymax + SLICE_HEIGHT * 1.01,
        SLICE_HEIGHT
    )

    centers = []
    widths = []
    counts = []

    for a, b in zip(edges[:-1], edges[1:]):
        selected = (y >= a) & (y < b)
        count = np.count_nonzero(selected)

        centers.append((a + b) / 2)
        counts.append(count)

        if count < MIN_SLICE_POINTS:
            widths.append(np.nan)
        else:
            xs = x[selected]
            widths.append(
                np.percentile(xs, 90)
                - np.percentile(xs, 10)
            )

    centers = np.asarray(centers)
    widths = np.asarray(widths)
    counts = np.asarray(counts)

    n = len(widths)

    if n < 12:
        return None, centers, widths

    valid = np.isfinite(widths)

    if np.count_nonzero(valid) < 10:
        return None, centers, widths

    filled = np.interp(
        np.arange(n),
        np.flatnonzero(valid),
        widths[valid]
    )

    smooth = np.array([
        np.median(
            filled[max(0, i - 1):min(n, i + 2)]
        )
        for i in range(n)
    ])

    begin = max(5, int(n * 0.45))
    end = min(n - 3, int(n * 0.90))

    best_y = None
    best_score = -np.inf

    for i in range(begin, end):

        before_start = i - 5
        after_end = i + 3

        if np.count_nonzero(
            valid[before_start:i]
        ) < 4:
            continue

        if np.count_nonzero(
            valid[i:after_end]
        ) < 3:
            continue

        if np.min(
            counts[i:after_end]
        ) < MIN_SLICE_POINTS:
            continue

        before = float(
            np.median(smooth[before_start:i])
        )

        after = float(
            np.median(smooth[i:after_end])
        )

        if before <= 0:
            continue

        reduction = before - after
        ratio = reduction / before

        if ratio < NECK_REDUCTION_RATIO:
            continue

        if reduction < NECK_MIN_REDUCTION:
            continue

        if before < 0.09 or after < 0.035:
            continue

        future = smooth[i:min(n, i + 4)]

        if np.max(future) > before * 0.92:
            continue

        score = ratio + 0.5 * reduction

        if score > best_score:
            best_score = score
            best_y = float(centers[i])

    return best_y, centers, widths


# =====================================================
# 6. RGB + 3D 융합
# =====================================================

def fuse_rgb_depth(rgb, xyz, cluster, neck_y, intr):
    h, w = rgb.shape[:2]

    search = make_ellipse(
        h, w,
        HEAD_CX, HEAD_CY,
        SEARCH_RX, SEARCH_RY
    )

    inner = make_ellipse(
        h, w,
        HEAD_CX, HEAD_CY,
        0.19, 0.27
    )

    core = make_ellipse(
        h, w,
        HEAD_CX, HEAD_CY,
        0.07, 0.10
    )

    gc = np.full(
        (h, w), cv2.GC_BGD, np.uint8
    )

    gc[search > 0] = cv2.GC_PR_BGD
    gc[inner > 0] = cv2.GC_PR_FGD

    z = xyz[:, :, 2]
    valid = z > 0
    head3d = cluster > 0

    not_head = valid & (~head3d)

    gc[not_head] = cv2.GC_BGD
    gc[head3d] = cv2.GC_FGD
    gc[(core > 0) & (~valid)] = cv2.GC_FGD

    if not np.any(gc == cv2.GC_FGD):
        return np.zeros((h, w), np.uint8)

    bg = np.zeros((1, 65), np.float64)
    fg = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(
            rgb, gc, None,
            bg, fg, 5,
            cv2.GC_INIT_WITH_MASK
        )

        mask = np.where(
            (gc == cv2.GC_FGD)
            | (gc == cv2.GC_PR_FGD),
            255, 0
        ).astype(np.uint8)

    except cv2.error:
        mask = cluster.copy()

    mask[not_head] = 0
    mask[search == 0] = 0

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (7, 7)
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    n, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    best_id = None
    best_score = -1

    for cid in range(1, n):
        area = stats[cid, cv2.CC_STAT_AREA]

        if area < 200:
            continue

        component = labels == cid
        overlap = np.count_nonzero(
            component & head3d
        )

        score = overlap + 0.05 * area

        if score > best_score:
            best_score = score
            best_id = cid

    result = np.zeros_like(mask)

    if best_id is None:
        return result

    result[labels == best_id] = 255

    # 프레임별 목 경계
    if neck_y is not None:

        y3d = xyz[:, :, 1]

        result[
            (z > 0) & (y3d > neck_y)
        ] = 0

        depths = z[head3d]

        if len(depths) > 0:
            typical_z = float(
                np.median(depths)
            )

            cut_row = int(np.clip(
                intr.ppy
                + intr.fy * neck_y / typical_z,
                0, h
            ))

            missing = z <= 0
            missing[:cut_row, :] = False

            result[missing] = 0

    return result


# =====================================================
# 7. 결과 영상 프레임 생성
# =====================================================

def make_video_frame(
    rgb, raw, mask, cluster, neck_y, intr, index
):
    h, w = rgb.shape[:2]

    left = rgb.copy()
    right = rgb.copy()

    head = mask > 0

    # ROI 초록색 표시
    right[head] = (
        right[head].astype(np.float32) * 0.55
        + np.array([0, 255, 0]) * 0.45
    ).astype(np.uint8)

    # 머리 외곽선
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        right, contours, -1,
        (0, 255, 255), 2
    )

    # 목 경계 표시
    if neck_y is not None:
        depths = raw[cluster > 0]

        if len(depths) > 0:
            # 이 함수에서 raw는 uint16이므로
            # 실제 거리 환산은 호출부가 전달한
            # intr 외에 scale이 필요함.
            # 정확한 행 위치는 아래 호출부에서
            # 전달되는 neck_row를 이용해 표시.
            pass

    # 화면 위쪽 정보 표시
    cv2.rectangle(
        left, (0, 0), (w, 42),
        (25, 25, 25), -1
    )

    cv2.rectangle(
        right, (0, 0), (w, 42),
        (25, 25, 25), -1
    )

    cv2.putText(
        left, "ORIGINAL RGB",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    cv2.putText(
        right, "3D HEAD ROI",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    # 프레임 번호
    cv2.putText(
        left, f"Frame {index:03d}",
        (12, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 255), 2
    )

    status = (
        f"Neck Y: {neck_y * 1000:.1f} mm"
        if neck_y is not None
        else "NECK NOT DETECTED"
    )

    cv2.putText(
        right, status,
        (12, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 255) if neck_y is None
        else (255, 255, 255),
        2
    )

    return left, right


# =====================================================
# 8. RealSense 녹화 파일 분석 + 영상 저장
# =====================================================

if not BAG_PATH.exists():
    raise FileNotFoundError(
        f"녹화 파일 없음: {BAG_PATH}"
    )

pipeline = rs.pipeline()
config = rs.config()

config.enable_device_from_file(
    str(BAG_PATH),
    repeat_playback=False
)

align = rs.align(rs.stream.color)

video_path = OUT / "head_roi_result.mp4"
writer = None
started = False

records = []
index = 0
written_frames = 0

try:
    profile = pipeline.start(config)
    started = True

    playback = profile.get_device().as_playback()
    playback.set_real_time(False)

    scale = (
        profile.get_device()
        .first_depth_sensor()
        .get_depth_scale()
    )

    print("Depth scale:", scale)
    print("ROI 영상 생성 시작")

    while index < MAX_FRAMES:

        try:
            frames = pipeline.wait_for_frames(10000)
        except RuntimeError:
            print("녹화 데이터 읽기 종료")
            break

        aligned = align.process(frames)

        color = aligned.get_color_frame()
        depth = aligned.get_depth_frame()

        if not color or not depth:
            continue

        current_index = index
        index += 1

        if current_index % FRAME_STEP != 0:
            continue

        rgb = np.asanyarray(
            color.get_data()
        ).copy()

        raw = np.asanyarray(
            depth.get_data()
        ).copy()

        fmt = color.profile.format()

        if fmt == rs.format.rgb8:
            rgb = cv2.cvtColor(
                rgb, cv2.COLOR_RGB2BGR
            )

        elif fmt != rs.format.bgr8:
            continue

        if raw.shape != rgb.shape[:2]:
            continue

        intr = (
            depth.profile
            .as_video_stream_profile()
            .get_intrinsics()
        )

        h, w = raw.shape

        # ---------------------------------------------
        # XYZ -> Cropping -> DBSCAN
        # ---------------------------------------------

        xyz = depth_to_xyz(
            raw, intr, scale
        )

        search = make_ellipse(
            h, w,
            HEAD_CX, HEAD_CY,
            SEARCH_RX, SEARCH_RY
        )

        spatial = make_spatial_mask(
            xyz, search
        )

        cluster, cluster_count = (
            cluster_head(xyz, spatial)
        )

        # ---------------------------------------------
        # 목 경계 탐지 + 최종 ROI
        # ---------------------------------------------

        neck_y, slice_y, slice_width = (
            find_neck_boundary(xyz, cluster)
        )

        mask = fuse_rgb_depth(
            rgb, xyz, cluster, neck_y, intr
        )

        # ---------------------------------------------
        # 나란히 볼 영상 구성
        # ---------------------------------------------

        left, right = make_video_frame(
            rgb, raw, mask,
            cluster, neck_y, intr,
            current_index
        )

        # 빨간색 목 경계선은
        # 3D 경계의 대표 깊이 투영값
        if neck_y is not None:

            measured_depths = xyz[:, :, 2][
                cluster > 0
            ]

            if len(measured_depths) > 0:

                typical_z = float(
                    np.median(measured_depths)
                )

                neck_row = int(np.clip(
                    intr.ppy
                    + intr.fy * neck_y / typical_z,
                    0, h - 1
                ))

                cv2.line(
                    right,
                    (0, neck_row),
                    (w - 1, neck_row),
                    (0, 0, 255),
                    2
                )

        combined = np.hstack(
            (left, right)
        )

        # ---------------------------------------------
        # MP4 작성기 초기화
        # ---------------------------------------------

        if writer is None:

            fourcc = cv2.VideoWriter_fourcc(
                *"mp4v"
            )

            writer = cv2.VideoWriter(
                str(video_path),
                fourcc,
                VIDEO_FPS / FRAME_STEP,
                (w * 2, h)
            )

            if not writer.isOpened():
                raise RuntimeError(
                    "MP4 VideoWriter 생성 실패"
                )

        writer.write(
            np.ascontiguousarray(combined)
        )

        written_frames += 1

        # ---------------------------------------------
        # 측정률 기록
        # ---------------------------------------------

        head = mask > 0
        total = int(np.count_nonzero(head))
        valid = int(np.count_nonzero(
            head & (raw > 0)
        ))

        ratio = (
            valid / total * 100
            if total > 0 else np.nan
        )

        records.append({
            "frame": current_index,
            "roi_pixels": total,
            "valid_pixels": valid,
            "valid_ratio": ratio,
            "neck_y_mm": (
                neck_y * 1000
                if neck_y is not None else ""
            ),
            "clusters": cluster_count
        })

        # ---------------------------------------------
        # 대표 프레임 이미지 저장
        # ---------------------------------------------

        if current_index in SAVE_FRAMES:

            prefix = f"frame_{current_index:03d}"

            save_png(
                prefix + "_comparison.png",
                combined
            )

            save_png(
                prefix + "_head_mask.png",
                mask
            )

            if len(slice_y) > 0:

                plt.figure(figsize=(7, 4))

                plt.plot(
                    np.asarray(slice_y) * 1000,
                    np.asarray(slice_width) * 1000
                )

                if neck_y is not None:
                    plt.axvline(
                        neck_y * 1000,
                        color="red",
                        linestyle="--"
                    )

                plt.xlabel("Camera Y (mm)")
                plt.ylabel("Slice width (mm)")
                plt.title(
                    f"Frame {current_index} - Neck"
                )
                plt.grid(True, alpha=0.3)
                plt.tight_layout()

                plt.savefig(
                    OUT / (
                        prefix + "_slice.png"
                    ),
                    dpi=160
                )

                plt.close()

        print(
            f"Frame {current_index:03d} | "
            f"ROI {total} | "
            f"Valid {ratio:.1f}% | "
            f"Neck {neck_y}"
        )

finally:
    if writer is not None:
        writer.release()

    if started:
        pipeline.stop()


# =====================================================
# 9. CSV 및 그래프 저장
# =====================================================

if records:

    with open(
        OUT / "roi_video_results.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        csv_writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        csv_writer.writeheader()
        csv_writer.writerows(records)

    plt.figure(figsize=(11, 4.5))

    plt.plot(
        [r["frame"] for r in records],
        [r["valid_ratio"] for r in records]
    )

    plt.xlabel("Frame")
    plt.ylabel("Valid Depth (%)")
    plt.title("Head ROI Depth Validity")
    plt.ylim(0, 105)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUT / "roi_video_validity_graph.png",
        dpi=180
    )

    plt.close()


print("\n====================================")
print("ROI 영상 생성 완료")
print("처리된 프레임:", written_frames)
print("영상 경로:", video_path)
print("====================================")
