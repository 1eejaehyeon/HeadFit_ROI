# HeadFit-ROI

**Intel RealSense D455 기반 머리 ROI(Region of Interest) 추출**

RGB 영상과 Depth 데이터를 이용해 배경에서 머리 영역을 구분하고, 유효한 Depth 픽셀을 확인하는 컴퓨터비전 프로젝트입니다.

## 1. 알고리즘 흐름

```text
RGB + Depth 입력
  ↓
RGB–Depth 정렬 (RealSense SDK)
  ↓
Depth → 3D XYZ 좌표 변환
  ↓
3D Spatial Cropping (관심 공간 선택)
  ↓
Voxel Downsampling + DBSCAN Clustering
  ↓
머리 후보 군집 선택
  ↓
3D Slice Analysis (머리·목 경계 후보)
  ↓
GrabCut + Morphology (RGB 기반 ROI 보완)
  ↓
최종 Head ROI Mask 및 Valid Depth 확인
```

### 3D Spatial Cropping
카메라 좌표계의 3D 상자 안에 있는 점만 남겨 먼 배경과 주변 물체를 1차로 제거합니다. 아래 값은 **현재 촬영 환경에 맞춰 수동으로 설정한 값**입니다.

```python
X_RANGE = (-0.22, 0.22)   # 좌우 [m]
Y_RANGE = (-0.28, 0.20)   # 위아래 [m], 아래가 +
Z_RANGE = (0.25, 1.05)    # 깊이 [m]
```

### DBSCAN Clustering
공간상에서 서로 가까운 3D 점들을 같은 군집으로 묶습니다. **Z(깊이)값만 비교하는 것이 아니라 X·Y·Z의 3차원 거리**를 사용합니다. 군집의 크기·중심 위치·깊이 등을 고려해 머리 후보를 선택합니다.

```python
DBSCAN(eps=0.030, min_samples=4, n_jobs=-1)
```

DBSCAN을 적용하기 전에 약 10 mm 단위로 점군을 축소해 계산량을 줄입니다.

### 3D Slice Analysis
선택된 3D 머리 후보를 카메라 Y축 방향으로 10 mm씩 나눠 단면 너비를 계산합니다.

\[W = P_{90}(X) - P_{10}(X)\]

`P10`, `P90`은 X좌표의 10·90백분위수입니다. 단면 폭이 일정 수준 이상 지속적으로 감소하는 구간을 **목 경계 후보**로 사용하며, 조건이 불충분하면 분리를 생략합니다.

### GrabCut 및 후처리
DBSCAN은 유효 Depth가 있는 점만 사용하므로 머리카락처럼 Depth가 누락된 부분을 표시하지 못할 수 있습니다. 현재 `roi_3d_v4.py`에서는 RGB GrabCut과 형태학적 연산을 이용해 **2D 머리 윤곽**을 보완합니다. 이 단계가 실제 Depth 값을 생성하는 것은 아닙니다.

> **단순화 대안:** 유효 Depth 픽셀만 필요한 실험에서는 GrabCut을 제외하고 선택된 DBSCAN 군집의 원본 Depth 픽셀로 ROI 마스크를 생성할 수 있습니다. 이 방식은 별도 코드 수정이 필요하며, 현재 `roi_3d_v4.py`의 구현 방식과는 다릅니다.

## 2. 개발 환경

- Python 3.10 (권장)
- Intel RealSense D455 / RealSense SDK (`pyrealsense2`)
- OpenCV, NumPy, scikit-learn, Matplotlib

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` 예시:

```text
numpy
opencv-python
scikit-learn
pyrealsense2
matplotlib
```

## 3. 폴더 구성

```text
HeadFit_ROI/
├── roi_3d_v4.py            # ROI 처리 메인 코드
├── roi_3d_video.py         # ROI 시각화 영상 생성 코드
├── README.md
├── requirements.txt
├── .gitignore
├── data/                    # 로컬 녹화 데이터 (GitHub 업로드 제외)
└── results/                 # 대표 프레임 결과 이미지
```

## 4. 실행 방법

1. RealSense 녹화 파일(예: `capture.db3`)을 로컬에 준비합니다.
2. 스크립트의 입력 경로를 실제 파일 위치에 맞게 수정합니다.
3. 아래 명령어를 실행합니다.

```bash
python roi_3d_v4.py
```

ROI 시각화 영상이 필요하면:

```bash
python roi_3d_video.py
```

실행 시 `FRAME_STEP`, `SAVE_FRAMES` 등은 코드 안의 설정값을 확인해 조정합니다. `capture.db3` 파일 확장자만으로 RealSense 녹화 파일임을 보장하지 않으며, RealSense SDK에서 열 수 있어야 합니다.

## 5. 대표 실험 프레임

| 프레임 | 확인 항목 |
|---|---|
| 50 | 머리 ROI 및 정수리 부분의 Depth 결손 |
| 150 | 머리 윤곽과 머리·목 경계 후보 |
| 200 | DBSCAN 머리 후보 군집과 최종 RGB-D ROI 마스크 차이 |

대표 결과는 `results/` 폴더에 저장할 수 있습니다. 두 결과의 차이는 **3D 군집(유효 Depth 기반)**과 **최종 2D 마스크(RGB를 통한 일부 영역 보완)**의 차이에서 발생합니다.

## 6. 한계

- 검은 머리카락 등에서 유효 Depth가 부족할 수 있습니다.
- Spatial Cropping의 좌표 범위는 촬영 위치가 변하면 조정해야 합니다.
- DBSCAN만으로 연결된 머리와 목을 완벽히 분리할 수 없습니다.
- RGB 기반 2D 마스크에 포함된 모든 픽셀이 유효한 3D 점을 갖는 것은 아닙니다.
- 정량적 성능(IoU 등)은 별도의 정답 마스크와 비교해 평가해야 합니다.

## 7. 참고자료

1. Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). *A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise*. KDD. https://www.dbs.ifi.lmu.de/Publikationen/Papers/KDD-96.final.frame.pdf
2. Rother, C., Kolmogorov, V., & Blake, A. (2004). *GrabCut: Interactive Foreground Extraction Using Iterated Graph Cuts*. ACM SIGGRAPH. https://www.microsoft.com/en-us/research/publication/grabcut-interactive-foreground-extraction-using-iterated-graph-cuts/
3. OpenCV Documentation — GrabCut / Morphology. https://docs.opencv.org/4.x/
4. scikit-learn — DBSCAN. https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html
5. Intel RealSense SDK. https://github.com/realsenseai/librealsense
