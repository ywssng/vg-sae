# VG-SAE 이론 검토 기록

2026년 12월 1일 한국시간. 네 명 모두 GPT-6.2 Sol, 추론 강도 max로 같은 전체 연구를 검토했다. 각각 새 문맥에서 시작했다. 같은 모델 계열이므로 네 의견을 독립 확률표본으로 해석할 근거는 없다. 전체 판정과 수학적 가정은 [이론 검토](THEORY_REVIEW_KO.md)에 있다.

| 검토자 | 세션 ID | 독립 보고 | 일반 속도 토론 턴 |
| --- | --- | --- | --- |
| A · Raman | <code>01a2313e-067c-7892-af49-55ad0d585cbe</code> | [A의 1차 검토](reviews/A-independent.md) | <code>01a2314d-8b0c-7843-a8ab-80a1247691fe</code> |
| B · Darwin | <code>01a2313e-06d3-73b2-8da4-8e248def30c1</code> | [B의 1차 검토](reviews/B-independent.md) | <code>01a2314d-8b87-7db3-94e6-96ae5afc8d84</code> |
| C · Planck | <code>01a2313e-06b8-7de1-9ff1-493dbee3613a</code> | [C의 1차 검토](reviews/C-independent.md) | <code>01a2314d-8c37-7790-8205-dc3445e18fdf</code> |
| D · Pascal | <code>01a2313e-069f-7c90-a07a-817a991946c9</code> | [D의 1차 검토](reviews/D-independent.md) | <code>01a2314d-8a5d-74f3-beb4-992217ffbc3b</code> |

19시 54분에 네 세션을 개설했다. 각자가 원격 작업본, 소스 및 수식을 읽고 웹에서 1차 문헌을 직접 검색하고 열었다. 검토자들이 열람한 자료에는 회귀형 variational garrote, 제한 볼츠만 기계의 결합상, 변분 응답, 가우스 위험 및 텐서 분해에 대한 원문이 있다. 각 보고서에는 사용한 정리·절·식과 VG-SAE에 적용할 때 추가되는 조건을 기록했다. 문헌 검색에는 deep-research, 증명 검토에는 ARIS proof-checker, 물리 유도에는 physicist-analyst와 physics-guide-solver, 근거의 범위 판단에는 scientific-critical-thinking 절차를 사용했다. 절차 출처는 [Kassis 등, Scientific Agent Skills](https://arxiv.org/abs/2609.00065)이다.

네 1차 검토의 완료 시각은 A 20:05:30, B 20:06:29, C 20:05:09, D 20:05:57이다. 다른 검토자의 1차 보고서는 20:06:36에 처음 함께 공개했다. 같은 프로젝트 폴더의 PI 질문은 1차 검토 중에도 열람할 수 있었다. B는 이 점을 토론에서 명시했고 C는 1차 보고서에 PI의 짝차분 추정식을 출처로 적었다. PI가 제안한 공통 명제를 별개의 네 발견으로 세지 않았다. 네 보고서를 공개한 뒤 C와 D의 새 사전 추정 결과도 토론 질문에 추가했다. [최초 과제](REVIEW_SCOPE.md) · [PI의 반증 요청](PI_QUESTIONS.md)

각 세션의 설정 기록에서 1차 요청의 ultrafast와 20:11:35 전후 네 세션 모두의 default 적용을 확인했다. 토론은 원래의 네 세션에서 같은 모델·추론 강도와 일반 속도로 이어졌다. 부모는 GPT-6.2 Astra max로, 20:09:50에 일반 속도 설정이 반영됐고 20:13:52에 시작한 다음 턴부터 실제 모델 요청에도 default가 기록됐다.

검토 당시 원격 main의 기준 커밋은 <code>c5506356a3bf67be3799206f3f4c4aad67dba8a4</code>이다. 논문은 당시 원격 작업본을 읽었다. 검토 시점의 SHA-256은 원고 <code>5a1d2360627484ec5990cabb3c4a2f5b9bdb151820d356e7104c25ec6d0b1215</code>, 구현 <code>f88524123b3d278b6dd0b6200a0058595d113f0d6fbe7eb2fdceb9b930821f3f</code>, 연구 계약 <code>68f97c74680ba910a882515d27c5053759657607c9d10221b1208c1e9f22af55</code>이다. 보존한 1차 의견 중 10월 이관 자료를 가리키는 링크는 원격 연구 작업본에서 열 수 있다.

## 두 번째 검토

네 사람이 먼저 상대의 1차 보고서와 PI 질문에 각각 답했다. A는 20:34:34, B는 20:26:58, C는 20:33:14, D는 20:33:31에 토론 보고서를 제출했다. 원점 이동 반례, 기준 행을 고른 뒤의 잡음 분포, 고정 후보 검정의 기권·보고 확률, 사전 열이 겹칠 때의 식별성을 직접 대조했다. 1차 세션에서 실제 웹 검색·원문 조회를 포함한 도구 호출 묶음은 각각 A 14회, B 15회, C 13회, D 13회였다. 이는 논문 수가 아니다. [A 토론](reviews/A-discussion.md) · [B 토론](reviews/B-discussion.md) · [C 토론](reviews/C-discussion.md) · [D 토론](reviews/D-discussion.md)

## 최종 상호 대조

네 검토자가 같은 한국어 종합본, 다른 세 사람의 토론 결론과 자신의 주장에 대한 답변을 다시 읽고 독립적으로 최종 판정을 남겼다. 네 명 모두 C와 D의 결과를 연결한 B §6.5, 충돌하는 사전 열의 모집단 식별, 평균을 중심화한 계수오차 부등식에 동의했다. 원고 검토 문구에는 오차가 반경 이하인 사건, 네 기준 행이 독립인 절단 가우스가 되는 조건, 세 행 묶음의 표본 단위, 디코더 대조군의 후보 범위와 대체 규칙을 반영했다. 마지막 판정에서 유지한 정리에 관한 미해결 증명 이견은 없었다. 원래 훈련 결과의 C2a·C2b는 미검증이다. [A 최종 판정](reviews/A-verdict.md) · [B 최종 판정](reviews/B-verdict.md) · [C 최종 판정](reviews/C-verdict.md) · [D 최종 판정](reviews/D-verdict.md)
