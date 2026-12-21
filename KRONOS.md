# 4.6-M · Kronos 사전학습 모델

[설치 파일 목록과 봉 정렬](rl_kronos.py) · [추론 계산](rl_kronos_torch.py) · [오프라인 단독 시험](test_rl_kronos.py)

ARGOS는 완성 봉 시점에 다음 봉의 예상 종가 변화율을 하나 만든다. 동일한 값 배열을 PPO와 Recurrent PPO가 관측에 사용할 수 있다. Kronos 가중치는 고정한다. 이 어댑터에는 계좌, 실제 시세 구독, 주문 전송 기능이 없다.

## 설치

상위 프로젝트 루트에서 전용 학습 Python 환경을 준비한다. 추론에 필요한 외부 패키지는 PyTorch, NumPy, safetensors다. 다음 명령은 Small과 공통 토크나이저를 설치한다. 두 크기를 동시에 설치하려면 맨 끝에 `--model both`를 붙인다.

```powershell
.\local\rl-env\Scripts\python.exe -I -B tools\setup_kronos.py
```

| 공식 배포본과 고정 버전 | 가중치 파일 크기 | safetensors SHA-256 |
|---|---:|---|
| [Tokenizer-base](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base/tree/0e0117387f39004a9016484a186a908917e22426) | 15,842,368 B | `59d85f6af76a2c3b8240ea06cb21db4213b4eeca053f246b23e29cf832fc6bee` |
| [Small](https://huggingface.co/NeoQuasar/Kronos-small/tree/901c26c1332695a2a8f243eb2f37243a37bea320) | 98,980,656 B | `b082dfcbd8e8c142a725c8bbb99781802f38fec81210e13479effb32b3c3e020` |
| [Base](https://huggingface.co/NeoQuasar/Kronos-base/tree/2b554741eca47781b64468546e77fef3e85130e6) | 409,264,008 B | `abff193acab6db1a0368e9773e75799d11403b6d054ee6d5f0a11aeabc5f4b83` |

- 각 폴더의 `config.json`과 `model.safetensors`만 `local/rl-models`에 저장한다. 전체 설치는 약 524MB다. 설치기는 이미 있는 파일을 덮어쓰지 않는다. 버전 충돌이나 손상 시 해당 파일을 별도 폴더로 옮겨 보존한 뒤 다시 설치한다.
- 앱의 준비 상태 확인은 경로와 크기만 검사한다. 실제 작업은 각 파일을 읽고 SHA-256이 일치한 동일 바이트에서 설정과 텐서를 불러온다. pickle이나 외부 모델 코드는 실행하지 않는다. 실행 도중 파일이 누락돼도 자동 다운로드하지 않는다.
- 공식 [모델과 토크나이저](https://github.com/shiyu-coder/Kronos/blob/67b630e67f6a18c9e9be918d9b4337c960db1e9a/model/kronos.py), [계층 구현](https://github.com/shiyu-coder/Kronos/blob/67b630e67f6a18c9e9be918d9b4337c960db1e9a/model/module.py)을 기준으로 PyTorch 함수형 추론을 구현했다. [원 저작권 및 MIT 라이선스](KRONOS-LICENSE.txt)를 포함한다.

## 인과적 입력과 출력

거래일마다 이력을 초기화한다. 입력은 한 종목의 날짜순 연속 1·5·15분 확정 봉이다. 각 봉에는 한국 시각을 나타내는 `+09:00` 마감 시각, 정수 시가·고가·저가·종가·거래량이 필요하다. 일중 간격 누락, 역순, 다른 날짜, 잘못된 가격 범위는 거절한다. 향후 거래일에 영향을 받는 전 구간 통계를 사용하지 않는다.

1. 당일 8개 봉이 모인 뒤부터 각 시점에 가장 최근의 최대 64개 봉을 사용한다. 현재 마감한 봉까지 포함한다. 거래대금 입력은 공식 OHLCV 대체 방법인 4개 가격의 평균과 거래량의 곱이다.
2. 열별 평균·표준편차를 각 관찰 창에서만 계산한다. FP32로 정규화하고 ±5로 제한한다. 같은 길이의 창만 최대 32개씩 처리하며 각 창의 시각·수치는 독립적이다.
3. 토크나이저와 두 단계 토큰의 최대 확률 선택을 거쳐 다음 1개 봉을 복원한다. 현재 종가 대비 예상 종가의 상대 변화율을 반환한다. 이는 예측 입력이다. 실현 수익률이나 체결 가격을 제공하지 않는다.
4. 학습용 `predict`는 당일 초기 7칸에 0을 채운 배열을 반환한다. 정책은 마지막 봉 뒤에 새 포지션을 열지 않는다. 모델·토크나이저 버전과 가중치 해시, 출력 해시, 장치, 계산 시간, 예측 개수는 메타데이터로 남긴다. 장치나 수치 연산 구현이 달라지면 예측 값이 미세하게 달라질 수 있다.

시점별 공동 추론은 `SharedPredictor(model_root, variant="small", device="cuda")` 한 개를 재사용하고 `predict_batch(watch, interval=5)`를 호출한다. `watch`는 여섯 자리 코드와 해당 종목의 당일 완성 봉 목록을 연결한 사전으로 1~20종목을 받는다. 이력이 8개 미만인 종목에는 `None`을 돌려준다. 외부에서 전달하는 시각의 신선도와 종목별 거래 가능 여부는 호출자가 별도로 확인한다.

## 검증 및 재현

```powershell
# 상위 프로젝트 루트에서 실행한다.
.\local\rl-env\Scripts\python.exe -B -m unittest discover -s modules\argos-ai -p test_rl_kronos.py
.\local\rl-env\Scripts\python.exe -I -B tools\verify_kronos.py --device cuda --model both
.\local\rl-env\Scripts\python.exe -I -B tools\verify_kronos.py --device cpu --model both
```

2026년 12월 21일 공식 코드의 `KronosPredictor.predict`에 8·24·64봉 합성 입력을 넣고 `pred_len=1, top_k=1, top_p=1, sample_count=1`로 기준 종가를 산출했다. 고정한 CPU 기준값과 자체 CPU 출력 간 차이는 6건 모두 0원이었다. CUDA도 동일한 6건을 0.01원 허용 오차 이내로 통과했다. CPU 4스레드, RTX 4070 Ti, PyTorch 2.11.0+cu128에서 측정했다.

| 모델 | 20종목 × 64봉 CPU | 동일 조건 CUDA | 12거래일 예측 CUDA | CUDA 텐서 최대 할당 |
|---|---:|---:|---:|---:|
| Small | 241.554ms | 13.122ms | 562ms | 182.77MiB |
| Base | 929.968ms | 24.284ms | 1,230ms | 527.06MiB |

20종목 값은 가상 시세로 모델을 미리 올린 뒤 10회 단일 배치 처리 시간의 중앙값이다. 12거래일 값은 일당 75개 봉을 써서 워밍업을 제외한 816개 예측을 만들며 모델 로드 시간을 포함한다. 메모리는 이 시험 프로세스의 PyTorch 텐서만 센다. 데이터 수신 지연, 운영체제의 그래픽 메모리, 다른 프로세스의 메모리, 실제 투자 성과를 측정하지 않았다. 같은 장치의 반복 GPU 예측 해시는 일치했으며 CPU와 GPU 사이의 최대 변화율 차이는 이 표본에서 약 0.000932bp였다.
