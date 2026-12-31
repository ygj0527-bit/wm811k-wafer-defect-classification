# WM-811K | Wafer Map Defect Pattern Classification
**제조 로트 단위 데이터 누수를 방지하고 공간적 특징을 활용한 웨이퍼 불량 패턴 8종 분류**

[기술 분석 보고서](reports/technical_report.md) · [독립 검증 코드](audit_fixed_results.py) · [검증 결과](reports/independent_audit.json)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikit-learn&logoColor=white) ![Reproduction](https://img.shields.io/badge/2026--12--31-test_metrics_reproduced-238636)

| 평가 항목 | 결과 |
|---|---:|
| 원본 웨이퍼맵 | 811,457 |
| 정제 불량맵 / 로트 | 25,411 / 8,017 |
| 최종 테스트 | 5,083 maps / 1,600 lots |
| Accuracy | **81.94%** |
| Macro-F1 | **0.7955** |
| Balanced accuracy | 82.01% |

**정확한 문제 범위:** 이미 알려진 불량 클래스의 패턴 분류이며 정상·미라벨 웨이퍼를 포함한 불량 검출이나 수율 예측이 아니다.

![Held-out confusion matrix](figures/wm_test_confusion.png)

## Approach
```mermaid
flowchart LR
 A[Wafer maps] --> B[Label / duplicate / conflict audit]
 B --> C[Lot-disjoint partition]
 C --> D[35 spatial features]
 D --> E[Validation macro-F1]
 E --> F[Frozen test and class-level error]
```

불량률 단독 모델과 위치·반경·각도·가장자리·공간 모양 특징을 비교. 검증 Macro-F1: 다수 클래스 .0689, 불량률 RF .4367, 공간 RF .7883. 선택 모델은 고정 홀드아웃에 한 번 적용했다.

## Reproduce
권장 환경 Python 3.12.16, RAM 10GB 이상, 디스크 여유 5GB 이상.
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python acquire_wm.py
python load_audit.py
python train_model.py
python audit_fixed_results.py
```

고정 해시·허용 글로벌 제한을 적용한 레거시 pickle 로더이며 임의 pickle에 사용하면 안 된다. 원본 및 행 단위 특징·예측은 Git에 포함하지 않는다. 집계 혼동행렬 감사만 실행할 때는 마지막 명령만 실행 가능하다.

## Evidence
- `acquire_wm.py` 원본 다운로드/해시 검증
- `load_audit.py` 데이터 정제, 로트 분할, 특징 계산
- `train_model.py` 평가 및 결과 저장
- `wm_*_results.json` 2026-12-31 재실행 결과
- `reports/original_*.json` 최초 실행 결과 보존
- 두 실습 노트북, 집계 그래프, 검증 문서

**데이터:** [WM-811K Kaggle 공개 배포본](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map), Wu, Jang & Chen (2015), DOI [10.1109/TSM.2014.2364237](https://doi.org/10.1109/TSM.2014.2364237). 원본 픽셀 예시·원본 데이터·행 단위 파생 데이터는 재배포하지 않는다.

**기여 범위:** AI 보조 학습 프로젝트. AI 지원 환경에서 원자료 재학습·평가를 수행했으며 연기정의 직접 재현 및 결과 해석은 별도 과제다. 실제 생산라인 성능 또는 신규 학술 성과를 주장하지 않는다.
