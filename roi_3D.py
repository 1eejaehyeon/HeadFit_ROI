
import csv
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
from sklearn.cluster import DBSCAN

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =========================================================
# 1. 기본 설정
# =========================================================

BASE = Path(__file__).resolve().parent
BAG_PATH = BASE / "capture.db3"

OUT = BASE / "output" / "roi_3d_v3"
OUT.mkdir(parents=True, exist_ok=True)

# 처음에는 5프레임마다 분석
# 결과가 괜찮으면 1로 변경
FRAME_STEP = 5
MAX_FRAMES = 450

DEPTH_MIN = 0.25
DEPTH_MAX = 1.20

# 카메라 좌표계 기준 3D Cropping (단위: m)
# X: 오른쪽(+), Y: 아래(+), Z: 카메라 앞(+)
X_RANGE = (-0.22, 0.22)
Y_RANGE = (-0.28, 0.20)
Z_RANGE = (0.25, 1.05)

# DBSCAN 설정 (단위: m)
VOXEL_SIZE = 0.010
DBSCAN_EPS = 0.030
DBSCAN_MIN_SAMPLES = 4

# 높이별 단면 분석
SLICE_HEIGHT = 0.010
MIN_SLICE_POINTS = 12
NECK_WIDTH_RATIO = 0.78

# RGB에서 머리를 탐색할 대략적인 영역
# 실제 머리 위치에 맞춰 조정 가능
HEAD_CX = 0.50
HEAD_CY = 0.40
SEARCH_RX = 0.28
SEARCH_RY = 0.36

# 대표 프레임
SAVE_FRAMES = {0, 50, 100, 150, 200, 250, 300, 350}


# =========================================================
# 2. 파일 저장
# =========================================================

def save_png(name, image):
    path = OUT / name
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"저장 실패: {path}")
    encoded.tofile(str(path))


def make_ellipse(h, w, cx, cy, rx, ry):
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(
        mask,
        (int(cx * w), int(cy * h)),
        (int(rx * w), int(ry * h)),
        0, 0, 360, 255, -1
    )
    return mask


# =========================================================
# 3. Depth -> XYZ
# =========================================================

def depth_to_xyz(depth_raw, intr, scale):
    h, w = depth_raw.shape

    v, u = np.indices((h, w))

    z = depth_raw.astype(np.float32) * scale
    x = (u - intr.ppx) * z / intr.fx
    y = (v - intr.ppy) * z / intr.fy

    return np.stack((x, y, z), axis=-1)


# =========================================================
# 4. 3D Spatial Cropping
# =========================================================

def make_spatial_mask(xyz, search_mask):
    x = xyz[:, :, 0]
    y = xyz[:, :, 1]
    z = xyz[:, :, 2]

    inside = (
        (x >= X_RANGE[0]) & (x <= X_RANGE[1])
        & (y >= Y_RANGE[0]) & (y <= Y_RANGE[1])
        & (z >= Z_RANGE[0]) & (z <= Z_RANGE[1])
        & (z >= DEPTH_MIN) & (z <= DEPTH_MAX)
        & (search_mask > 0)
    )

    return inside


# =========================================================
# 5. Voxel Downsampling + DBSCAN
# =========================================================

def cluster_head(xyz, spatial_mask):
    h, w = spatial_mask.shape

    selected_xyz = xyz[spatial_mask]

    empty = np.zeros((h, w), np.uint8)

    if len(selected_xyz) < 100:
        return empty, 0

    # 같은 voxel의 점들을 묶어 DBSCAN 계산량 감소
    voxel = np.floor(
        selected_xyz / VOXEL_SIZE
    ).astype(np.int32)

    unique_voxel, inverse = np.unique(
        voxel,
        axis=0,
        return_inverse=True
    )

    if len(unique_voxel) < 20:
        return empty, 0

    voxel_xyz = (
        unique_voxel.astype(np.float32) + 0.5
    ) * VOXEL_SIZE

    labels = DBSCAN(
        eps=DBSCAN_EPS,
        min_samples=DBSCAN_MIN_SAMPLES,
        n_jobs=-1
    ).fit_predict(voxel_xyz)

    valid_labels = np.unique(labels[labels >= 0])

    if len(valid_labels) == 0:
        return empty, 0

    # voxel -> 원본 픽셀
    pixel_labels = labels[inverse]

    yy, xx = np.where(spatial_mask)

    # 머리 예상 중심
    target_u = w * HEAD_CX
    target_v = h * HEAD_CY

    best_label = -1
    best_score = -np.inf

    # 가장 큰 군집이 아니라
    # 화면 중심과의 거리 및 점 분포로 선택
    for cid in valid_labels:
        choose = pixel_labels == cid

        count = int(np.count_nonzero(choose))
        if count < 80:
            continue

        uu = xx[choose]
        vv = yy[choose]
        points = selected_xyz[choose]

        cx = float(np.median(uu))
        cy = float(np.median(vv))
        cz = float(np.median(points[:, 2]))

        dist = np.hypot(
            (cx - target_u) / w,
            (cy - target_v) / h
        )

        # 멀리 있는 큰 배경 군집보다
        # 중앙의 비교적 가까운 군집 우선
        score = (
            np.log1p(count)
            - 18.0 * dist
            - 2.0 * cz
        )

        if score > best_score:
            best_score = score
            best_label = cid

    if best_label < 0:
        return empty, len(valid_labels)

    chosen = pixel_labels == best_label

    result = np.zeros((h, w), np.uint8)
    result[yy[chosen], xx[chosen]] = 255

    return result, len(valid_labels)


# =========================================================
# 6. 높이별 3D 단면 분석 -> 목 경계 찾기
# =========================================================

def find_neck_boundary(xyz, cluster_mask):
    points = xyz[cluster_mask > 0]

    if len(points) < 250:
        return None, [], []

    x = points[:, 0]
    y = points[:, 1]

    y_min = float(np.percentile(y, 2))
    y_max = float(np.percentile(y, 98))

    if y_max - y_min < 0.07:
        return None, [], []

    edges = np.arange(
        y_min,
        y_max + SLICE_HEIGHT,
        SLICE_HEIGHT
    )

    centers = []
    widths = []

    for a, b in zip(edges[:-1], edges[1:]):
        selected = (y >= a) & (y < b)

        if np.count_nonzero(selected) < MIN_SLICE_POINTS:
            centers.append((a + b) / 2)
            widths.append(np.nan)
            continue

        xs = x[selected]

        # 단순 최대/최소보다 이상값에 덜 민감
        width = (
            np.percentile(xs, 90)
            - np.percentile(xs, 10)
        )

        centers.append((a + b) / 2)
        widths.append(float(width))

    centers = np.asarray(centers)
    widths = np.asarray(widths)

    if len(widths) < 8:
        return None, centers, widths

    finite = np.isfinite(widths)

    if np.count_nonzero(finite) < 6:
        return None, centers, widths

    # 결측 단면을 보간해서 폭 변화 완화
    smooth = np.interp(
        np.arange(len(widths)),
        np.flatnonzero(finite),
        widths[finite]
    )

    smooth = np.convolve(
        np.pad(smooth, (1, 1), mode="edge"),
        np.ones(3) / 3,
        mode="valid"
    )

    peak = float(np.max(smooth))

    if peak < 0.045:
        return None, centers, widths

    # 머리 아래쪽에서만 목 후보 탐색
    # 상단의 좁은 정수리를 목으로 오판하지 않도록 함
    n = len(smooth)
    begin = max(2, int(n * 0.48))
    end = min(n - 2, int(n * 0.88))

    neck_y = None

    for i in range(begin, end):
        previous = float(
            np.max(smooth[max(0, i - 5):i])
        )

        current = float(smooth[i])
        next_width = float(smooth[i + 1])

        # 충분히 넓었던 머리 단면이
        # 일정 비율 이하로 좁아진 경우
        if (
            previous >= peak * 0.75
            and current <= previous * NECK_WIDTH_RATIO
            and next_width <= previous * 0.90
        ):
            neck_y = float(centers[i])
            break

    return neck_y, centers, widths


# =========================================================
# 7. RGB GrabCut + 3D 군집 융합
# =========================================================

def fuse_rgb_depth(rgb, xyz, spatial, cluster, neck_y, intr):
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

    # 배경 / 확률적 전경 / 확실한 전경
    gc = np.full(
        (h, w),
        cv2.GC_BGD,
        dtype=np.uint8
    )

    gc[search > 0] = cv2.GC_PR_BGD
    gc[inner > 0] = cv2.GC_PR_FGD

    # 3D에서 선택한 군집은 머리 전경 후보
    # 단, DBSCAN 결과가 오검출일 수 있으므로
    # 후속 결과 검증이 필요
    cluster_fg = cluster > 0

    # 공간 내의 유효 Depth인데 머리 군집에
    # 포함되지 않은 픽셀은 배경으로 취급
    valid_depth = xyz[:, :, 2] > 0

    not_head = (
        valid_depth
        & (~cluster_fg)
    )

    gc[not_head] = cv2.GC_BGD

    # 군집 점은 확실한 전경
    gc[cluster_fg] = cv2.GC_FGD

    # 머리카락처럼 Depth가 없는 중심부 보존
    # 단, 다른 유효 Depth가 있는 배경은 제외
    missing_core = (
        (core > 0)
        & (~valid_depth)
    )

    gc[missing_core] = cv2.GC_FGD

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
    except cv2.error:
        return cluster.copy()

    mask = np.where(
        (gc == cv2.GC_FGD)
        | (gc == cv2.GC_PR_FGD),
        255, 0
    ).astype(np.uint8)

    # 유효 Depth가 있는데 선택한 군집이
    # 아니라면 최종 마스크에서도 제외
    mask[not_head] = 0
    mask[search == 0] = 0

    # 실제 깊이값이 없는 머리카락의 작은 빈틈 보완
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # 중심 연결 성분 유지
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    best_id = None
    best_overlap = -1

    for cid in range(1, n):
        area = stats[cid, cv2.CC_STAT_AREA]
        if area < 200:
            continue

        component = labels == cid
        overlap = np.count_nonzero(
            component & cluster_fg
        )

        score = overlap + 0.05 * area

        if score > best_overlap:
            best_overlap = score
            best_id = cid

    result = np.zeros_like(mask)

    if best_id is not None:
        result[labels == best_id] = 255

    # 3D 높이 기준으로 목 아래 제거
    if neck_y is not None:
        y3d = xyz[:, :, 1]
        z3d = xyz[:, :, 2]

        # 유효 Depth 픽셀은 실제 3D Y로 판단
        remove_valid = (
            (z3d > 0)
            & (y3d > neck_y)
        )
        result[remove_valid] = 0

        # Depth=0인 RGB 픽셀은
        # 대표 거리에서 3D 경계를 2D로 투영
        depths = xyz[:, :, 2][cluster_fg]

        if len(depths) > 0:
            typical_z = float(np.median(depths))
            projected_v = (
                intr.ppy
                + intr.fy * neck_y / typical_z
            )

            cut_row = int(np.clip(
                projected_v, 0, h
            ))

            missing = z3d <= 0
            missing[0:cut_row, :] = False
            result[missing] = 0

    return result


# =========================================================
# 8. 저장용 시각화
# =========================================================

def visualize(rgb, depth_raw, spatial, cluster, final_mask):
    h, w = depth_raw.shape

    overlay = rgb.copy()

    head = final_mask > 0
    valid = depth_raw > 0

    # 초록 = ROI 내부에서 Depth 유효
    # 빨강 = ROI 내부에서 Depth 결손
    green = head & valid
    red = head & (~valid)

    overlay[green] = (
        0.5 * rgb[green]
        + 0.5 * np.array([0, 255, 0])
    ).astype(np.uint8)

    overlay[red] = (
        0.5 * rgb[red]
        + 0.5 * np.array([0, 0, 255])
    ).astype(np.uint8)

    def colored_mask(m, color):
        out = np.zeros_like(rgb)
        out[m > 0] = color
        return out

    spatial_img = colored_mask(
        spatial.astype(np.uint8) * 255,
        (255, 255, 255)
    )

    cluster_img = colored_mask(
        cluster,
        (255, 255, 255)
    )

    return spatial_img, cluster_img, overlay


# =========================================================
# 9. RealSense 재생 및 전체 분석
# =========================================================

if not BAG_PATH.exists():
    raise FileNotFoundError(
        f"파일 없음: {BAG_PATH}"
    )

pipeline = rs.pipeline()
config = rs.config()

config.enable_device_from_file(
    str(BAG_PATH),
    repeat_playback=False
)

align = rs.align(rs.stream.color)
started = False

records = []
frame_index = 0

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

    while frame_index < MAX_FRAMES:
        try:
            frames = pipeline.wait_for_frames(10000)
        except RuntimeError:
            print("녹화 프레임 읽기 종료")
            break

        aligned = align.process(frames)
        color = aligned.get_color_frame()
        depth = aligned.get_depth_frame()

        if not color or not depth:
            continue

        current_index = frame_index
        frame_index += 1

        if current_index % FRAME_STEP != 0:
            continue

        rgb = np.asanyarray(color.get_data()).copy()
        raw = np.asanyarray(depth.get_data()).copy()

        fmt = color.profile.format()

        if fmt == rs.format.rgb8:
            rgb = cv2.cvtColor(
                rgb, cv2.COLOR_RGB2BGR
            )
        elif fmt != rs.format.bgr8:
            print("지원하지 않는 RGB 형식:", fmt)
            continue

        if raw.shape != rgb.shape[:2]:
            print("RGB/Depth 크기 불일치")
            continue

        intr = (
            depth.profile
            .as_video_stream_profile()
            .get_intrinsics()
        )

        h, w = raw.shape

        # 1. XYZ 변환
        xyz = depth_to_xyz(raw, intr, scale)

        # 2. 영상 내 대략적인 탐색 공간
        search = make_ellipse(
            h, w,
            HEAD_CX, HEAD_CY,
            SEARCH_RX, SEARCH_RY
        )

        # 3. 3D Cropping
        spatial = make_spatial_mask(
            xyz, search
        )

        # 4. DBSCAN
        cluster, cluster_count = cluster_head(
            xyz, spatial
        )

        # 5. 목 경계 추정
        neck_y, slice_y, slice_width = (
            find_neck_boundary(xyz, cluster)
        )

        # 6. RGB + 3D 융합
        final_mask = fuse_rgb_depth(
            rgb, xyz, spatial,
            cluster, neck_y, intr
        )

        # 7. Depth 유효율
        head = final_mask > 0

        total = int(
            np.count_nonzero(head)
        )

        valid_count = int(
            np.count_nonzero(
                head & (raw > 0)
            )
        )

        ratio = (
            100.0 * valid_count / total
            if total > 0
            else np.nan
        )

        records.append({
            "frame": current_index,
            "clusters": cluster_count,
            "neck_y_m": (
                neck_y if neck_y is not None else ""
            ),
            "roi_pixels": total,
            "valid_pixels": valid_count,
            "valid_ratio": ratio
        })

        print(
            f"Frame {current_index:03d} | "
            f"Clusters {cluster_count} | "
            f"ROI {total} | "
            f"Valid {ratio:.1f}% | "
            f"Neck {neck_y}"
        )

        # 8. 대표 프레임 결과 저장
        if current_index in SAVE_FRAMES:
            prefix = f"frame_{current_index:03d}"

            spatial_img, cluster_img, validity = (
                visualize(
                    rgb, raw, spatial,
                    cluster, final_mask
                )
            )

            save_png(prefix + "_rgb.png", rgb)

            save_png(
                prefix + "_spatial.png",
                spatial_img
            )

            save_png(
                prefix + "_cluster.png",
                cluster_img
            )

            save_png(
                prefix + "_head_mask.png",
                final_mask
            )

            save_png(
                prefix + "_validity.png",
                validity
            )

            # 실제 원본 Depth 유지
            # ROI 밖은 0으로 저장
            roi_depth = raw.copy()
            roi_depth[~head] = 0

            np.save(
                OUT / (prefix + "_depth.npy"),
                roi_depth
            )

            # 높이별 단면 그래프
            if len(slice_y) > 0:
                plt.figure(figsize=(7, 4))
                plt.plot(
                    np.asarray(slice_y) * 1000,
                    np.asarray(slice_width) * 1000,
                    marker=".",
                    label="Slice width"
                )

                if neck_y is not None:
                    plt.axvline(
                        neck_y * 1000,
                        linestyle="--",
                        label="Neck candidate"
                    )

                plt.xlabel("Camera Y (mm)")
                plt.ylabel("Slice width (mm)")
                plt.title(
                    f"3D Slice Profile - Frame {current_index}"
                )
                plt.grid(True, alpha=0.3)
                plt.legend()
                plt.tight_layout()

                plt.savefig(
                    OUT / (prefix + "_slice.png"),
                    dpi=160
                )
                plt.close()

finally:
    if started:
        pipeline.stop()


# =========================================================
# 10. CSV 및 전체 그래프 저장
# =========================================================

if not records:
    raise RuntimeError("분석 결과가 없습니다.")

csv_path = OUT / "roi_3d_results.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(records[0].keys())
    )
    writer.writeheader()
    writer.writerows(records)

frames = [r["frame"] for r in records]
ratios = [r["valid_ratio"] for r in records]

plt.figure(figsize=(11, 4.5))
plt.plot(
    frames,
    ratios,
    label="3D ROI Valid Depth (%)"
)
plt.xlabel("Frame")
plt.ylabel("Valid Depth (%)")
plt.title("3D ROI Depth Validity")
plt.ylim(0, 105)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(
    OUT / "roi_3d_validity_graph.png",
    dpi=180
)
plt.close()

print("\n============================")
print("3D ROI 분석 완료")
print("분석 프레임 수:", len(records))
print("결과 저장:", OUT)
print("============================")
