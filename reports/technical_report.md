# R-002 | Technical analysis and validation report
2026-12-31 · WM-811K lot-disjoint evaluation

## Data preparation
Kaggle 공개 배포본 ZIP SHA-256 `0e4bd4316a110a04e475a88071f5e1c7fe4303b12ee53c851d2cae4d995a93e2`, PKL SHA-256 `1d04fccb3dd3176b276878b926b20fead7e077c5751e4d353ea9741a5e7b5c65` 확인. 약 2.1GB 원본 PKL이며 정해진 파일의 허용 글로벌만 제한적으로 로드했다.

전체 811,457개 / 라벨 있음 172,950개 / 정상 147,431개 / 불량 25,519개. 동일 해시 상충 라벨 14 그룹 28행 제외, 정상 및 중복 제외 후 불량 25,411개 / 8,017개 로트. 맵의 0/1/2는 배경·정상·불량 다이다.

![Class counts](../figures/wm_class_counts.png)

## Validation design
Nested StratifiedGroupKFold: seed42 5분할 중 1개 테스트, seed43 내부 4분할 중 1개 검증. 학습 15,246 / 검증 5,082 / 테스트 5,083. 로트 교집합 0. 맵 해시 중복 제거. 35개 공간적 특징은 불량률, 반경·각도·경계/내부 및 불량 다이 분포 형태. 로트, 라벨, 원본 맵 해시·행번호·크기를 모델 입력에 사용하지 않는다.

| 검증 후보 | Macro-F1 |
|---|---:|
| 다수 클래스 | .0689 |
| 불량률 RF | .4367 |
| 공간 특징 RF | .7883 |

RF 180 trees, depth12, min leaf3, balanced, seed42. 검증 기준 선택 후 고정 테스트.

## Fixed test and error analysis
최종 정확도 4,165/5,083=81.94%, Macro-F1 .7955, balanced accuracy 82.01%. 기준선 정확도 38.07%, Macro-F1 .0689.

![Held-out confusion matrix](../figures/wm_test_confusion.png)

| 클래스 | Test n | Precision | Recall |
|---|---:|---:|---:|
| Center | 858 | 92.32% | 95.22% |
| Donut | 111 | 73.64% | 85.59% |
| Edge-Loc | 1030 | 69.09% | 82.23% |
| Edge-Ring | 1935 | 98.41% | 86.56% |
| Loc | 714 | 74.55% | 57.42% |
| Near-full | 29 | 100% | 100% |
| Random | 170 | 82.35% | 90.59% |
| Scratch | 236 | 36.80% | 58.47% |

빈도가 가장 높은 오분류 Edge-Ring→Edge-Loc 236건, Loc→Scratch 138건. Near-full의 완벽 분류는 테스트 29건의 결과로만 해석한다. Scratch F1 0.4517은 개선 우선순위 후보이다.

테스트 로트 단위로 2,000회 bootstrap(seed42) resampling한 기술적 95% 구간: Accuracy 79.87–83.79%, Macro-F1 .7760–.8112. 실제 신규 생산 로트나 공장으로의 일반화 성능은 아니다.

## Reproduction audit
- 동일 원본 PKL 해시와 split manifest 해시 확인. 전체 데이터 검증·특징 추출·재학습 재실행.
- 분할 수, 선택 후보, 평가 지표, 혼동행렬, 클래스 지표 동일. 특징 CSV 및 확률 포함 예측 CSV의 해시는 두 실행에서 달랐다. 최초 행 단위 파일이 패키지에 없어 차이 원인을 단정할 수 없다. **집계 성능 재현, 바이트 단위 완전 재현 미확인**.
- 현재 루트 JSON은 재실행 버전; 최초 실행 JSON은 reports/original_*에 보존했다. 새 결과와의 해시 및 예측 혼동행렬 일치 확인.
- requirements의 설치 오류 `sklearn==1.8.0`을 실제 설치 배포명 `scikit-learn==1.8.0`으로 정정.
- [독립 감사 JSON](independent_audit.json).

## Limitations
정상과 미라벨을 제외한 조건부 분석. 원본 시간·장비 정보 부재, 정확 중복과 로트 교집합만 검증했으므로 유사 맵, 장비·공장 간 일반화는 미검증. 후속 개선은 별도 개발 데이터 및 사전 정의된 평가에서 진행한다.
