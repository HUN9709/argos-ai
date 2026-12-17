# AI 모듈 검증 시나리오

이 저장소 루트에서 `python -B run.py`로 통합 앱과 같은 결과를 확인한다. `python -B replay.py`는 상세 결과만 출력한다.

| 시점 | 상황 | 기대 결과 |
|---|---|---|
| 100초 | G의 가격과 F의 LLM 점수가 도착하지 않았다. | G는 공통 모집단에서 빠지고 F는 가격 기준으로만 평가된다. 미래 점수는 `null`로 남는다. |
| 100초 | 두 전략이 공통 모집단에서 각각 상위 3개를 선정한다. | 가격 기준은 A·B·C, 모의 LLM은 A·D·E를 고른다. 공통 시세 범위는 A~E다. |
| 101초 | B는 거래정지, C는 매도 잔량 부족, E는 시세 누락이다. | 가격 계좌는 A만 체결해 비용 10원, 모의 LLM 계좌는 A·D를 체결해 비용 20원을 지불한다. |
| 검증 시작 100초 | 정답이 99초에 알려진 표본과 종료가 100초 이후인 표본이 섞여 있다. | `training_before_100`에는 80초에 시작해 98초에 끝난 표본 하나만 남는다. |

## 자동 검증

`python -B -m unittest discover -v`로 [재생 테스트](test_replay.py)를 실행한다.

- `test_future_scores_never_change_decisions`는 미래 점수를 바꿔도 결과가 같고 분석이 모두 늦으면 해당 전략의 선정 목록이 비는지 확인한다.
- `test_no_same_tick_late_or_unaffordable_fills`는 판단 시점의 호가, 지연 호가, 비용을 지불할 현금이 부족한 경우의 체결을 막는다.
- `test_reject_ambiguous_inputs`는 중복 종목·호가, 모집단 크기와 같은 K를 거부한다.
- `test_repeatable_despite_input_order_and_ties`와 `test_app_demo_is_repeatable_and_serializable`은 순서와 동점에 따른 재현성, JSON 직렬화와 호출 간 독립성을 확인한다.

현재 검증 범위는 한 시점의 모의 비교다. 여러 거래일의 평가자산, 실제 모델 성능과 실계좌 수익 검증은 포함하지 않는다.
