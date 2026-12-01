# VG-SAE 논문 이론 검토 C · 독립 1차 · 2026-12-01

VG-SAE의 기여를 **조건부 선택 자유에너지로 SAE를 설계하고, 반복 학습에서 측정한 선택 변동이 생성밀도와 모델 선택에 어떤 정보를 주는지 검사하는 연구**로 잡는 것이 가장 설득력 있다. 현재 원고에는 C1의 기전 결과와 C2의 측정 한계까지 실을 수 있다. 아래에서는 원래 native hard-mask 추정기에 대해 **선택 법칙 → 표본오차 → 자유 척도·절편을 둔 곡선의 위치 오차**를 연결한다. 별도의 정리에서 그 위치 오차가 배포 정책의 hard coefficient NMSE에 도움이 되는 조건을 제시한다. 실제 최적화 반복에 이 충분조건이 성립하는지와 두 확증 endpoint는 열려 있다.

12월 1일 20:43 이론 감사 뒤의 새 원고 검토다. 기준은 deepstat의 작업 트리(HEAD 00d09de5 포함), 특히 [현재 APS 원고](../../../../tex/aps/apssamp.tex), [논문 계획](../../../../PAPER_PLAN.md), [연구 브리프](../../../../RESEARCH_BRIEF.md), [연구 계약](../../../../idea-stage/docs/research_contract.md), [실험계획](../../../EXPERIMENT_PLAN.md), [실행 추적](../../../EXPERIMENT_TRACKER.md)이다. 9월 23일 first-principles 의도, 9월 30일 물리·ensemble 개정, 10월 이관 이후의 개별 결과는 [프로젝트 메모리](../../../../.agents/project-memory.md)와 아래 원자료에 따라 범위를 구분했다. 공개 문헌은 공개 개념으로 검색해 원문을 대조했다. 수식은 해석적으로 유도했고 역사적 수치는 저장된 보고에서 인용했다.

## 1. 원고에 실을 증거와 아직 검사할 가설

| 원고의 질문 | 확인한 근거와 그 범위 |
| --- | --- |
| C1. 조건부 상호작용과 추론오차 | 3개 세계의 135 exact cells에서 직교 대조는 인수분해하며, 지정한 양의 겹침에서는 해당 쌍의 음의 공분산과 reverse-KL gap이 관찰됐다. 9 frozen fits의 직교 로짓은 표현 가능하다. 학습 잔차에는 유한 최적화가 포함된다. 다중 시작 best-found MF는 곱근사 최솟값의 상한이다. 인코더 값을 비교 후보에 포함하면 발견한 개선량은 인코더 초과 KL의 하한이다. cosine .95의 3개 세계에서 refinement는 KL을 낮추면서 Brier·marginal NLL·marginal error를 악화시켰다. 1개 잔차 실패를 보존한다. 11,752/17,280의 안정 내부 반응과 ambient rotation은 원 캠페인 재사용이다. |
| C1. 학습 목적과 판독 | 54개 joint fits에서 \(\gamma=2\)인 profiled variance deletion은 mean MSE .01805→.000179, full stochastic MSE .03222→4.00493, hard MSE .02472→1.05227이었다. 비교에 precision 재반응이 포함된다. 같은 full risk로 재평가했다. TopK \(k=2\)는 의미 있는 대조이며 L1의 관측 count는 약 6.57–15.58이라 해당 표로 matched-count 우위를 말할 수 없다. Phase 1의 hard effective-code count와 Phase 2의 gate occupancy를 표에서 구별한다. |
| C2a. 곡선이 측정되는가 | A0 ideal·가변 count·불균등 firing은 주어진 부류 평균 구조의 대조다. 중복 및 부류 내 이질성이 있어도 shape-valid였고 후자의 \(q=.1875,\hat q=.182\)는 허용된 모형 위반에서 위치가 움직일 수 있음을 보여 준다. W1은 두 세계의 350 fits, 1,050 snapshots, 96 분석을 완료했다. \(E_{\rm opt}\) hard basic의 4k/8k 공통점은 두 세계 각각 한 점이다. 96 분석 모두 0–3점이어서 7점 gate에 미달했고, 963 제외는 coverage 때문이었다. 직교 쪽은 시험한 field 범위의 낮은 쪽이 부족했고 random 쪽은 넓은 범위 안의 run별 구멍이 문제였다. 저장 근거는 당시 finite bank에 한정된다. |
| C2a·C2b. 보완 분기의 결과 | 21-fit·9-fit 탐색도 coverage를 복구하지 못했다. 4-source precision reset은 기존 오답 3개 중 0개를 복구했다. 조건부 exact inference는 저장된 4개 상태의 4,096개 hard 결정을 바꾸지 않았다. frozen orientation의 192개 단독 flip은 목적값을 올렸다. 각 결과는 해당 상태와 개입을 제한한다. 별도의 common-field soft 24곡선은 13–17점을 얻었지만 모두 경계 또는 넓은 profile로 보류했다. 이 쪽의 작은 잔차와 W1의 측정 실패는 서로 다른 관찰이다. |
| 현재 판정 | BR5 measurement_unresolved, W2 gated, C2a와 C2b unentered. \(q^\star=L_0^\star/L\)은 feature granularity와 width를 지정한 교사의 모집단 target이다. 합성 count 정확도와 동일 bank의 recovery 개선에는 각각 별도 증거가 필요하다. |

[Phase 1 사전 고정 결과](../../vg-sae-first-principles-20260924/EXPERIMENT_RESULTS.md) · [APS 증거·출처 장부 E101–E106](../../../../tex/aps/SOURCE_LEDGER.md) · [W1 결과와 제외 사유](../../vg-sae-cloud-20260930/BRIDGE_RESULT.md) · [W1 사전계획](../../vg-sae-cloud-20260930/EXPERIMENT_PLAN.prespecified.md) · [10월 결정 장부](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-cloud-20260930/SCIENTIFIC_DECISION_LEDGER_20261001.md) · [이관 상태 감사](../../vg-sae-colab-continuation-20261003/RESEARCH_STATE_AUDIT.md)

9월의 초기 개발은 C2의 확증 분모와 구분한다. 9월 21일의 저장 checkpoint 546개 선정은 한 훈련 세계의 성능 거래를 보였고, moment-\(\beta\) 초기화의 일관된 이득이나 순차 amplitude 보정의 채택 근거를 주지 못했다. 9월 22일의 세 pilot(225/72/54 fits)에는 제한된 matched-\(L_0\) recovery 신호, finite-budget scalar prior의 비지지, covariance 개입의 total-effect 사례가 섞여 있다. 해당 scalar prior가 정상점에 수렴했다는 근거도 부족했다. 이 결과들은 현재 알고리즘을 좁히는 근거이며 독립 world 수를 늘리지 않는다. [9월 21일 개발 기록](../../../../idea-stage/runs/vg-sae-development-20260921/README.md) · [9월 22일 pilot 기록](../../../../idea-stage/runs/vg-sae-sparse-but-wrong-20260922/README.md) · [프로젝트 메모리 300–361행](../../../../.agents/project-memory.md#L300)

## 2. C1에서 유지할 수식과 추가할 경계

**조건부 모형.** \(y=x-b,\ B_j\sim{\rm Bern}(m_j(x))\)를 입력에서 고정한 \(a_j(x)\)와 함께 쓰면, 평균 코드 \(m\odot a\)의 제곱잔차에 \(\sum_j m_j(1-m_j)a_j^2\|d_j\|^2\)를 더하면 stochastic 제곱위험이 된다. 독립을 풀면 \(2\sum_{i<j}\operatorname{Cov}_Q(B_i,B_j)a_i a_jd_i^\top d_j\)가 더해진다. \(\mathcal E(s)=\beta\|y-D(s\odot a)\|^2/2+\gamma N(s)\), \(N=\sum_j s_j\)에 대해 \(F(Q)+\log Z_c=\mathrm{KL}(Q\|p_c)\). 원래 VG는 여러 관측이 전역 비트 하나를 공유한다. 현재 구현은 입력마다 벡터 원자를 고르고, 입력에서 계산한 진폭을 사용한다. 따라서 \(Z_c\)는 support에 대한 정규화다. 관측에 앞서 고정한 진폭을 사용하는 Gaussian binary sparse coding(BSC)은 \(X\)에 대한 정규화된 대조 모형이 된다. APS eq:energy, eq:kl-identity와 코드가 일치한다. 코드의 free_energy docstring은 conditional support surrogate로 바로잡는 편이 정확하다. [APS §Selection model](../../../../tex/aps/apssamp.tex#L203) · [sae_model.py, 181–316행](../../../../src/sae_model.py#L181) · [Kappen–Gómez, §2 식 (2)–(11), §4](https://link.springer.com/article/10.1007/s10994-013-5427-7) · [Henniges et al., BSC §2–3 식 (1), (2), (8)](https://static.notion-static.com/751c67948dfc49ea9372e0ad6c00d6bc/Binary_Sparse_Coding.pdf)

**정규화와 field.** \(p_\gamma=\sigma(-\gamma)\)이면 \(-\log P_\gamma=\gamma N+L\log(1+e^{-\gamma})\). 엔트로피 계수 1에서만 표시된 \(R\)이 이 사전에 대한 KL이다. Kappen–Gómez의 convention은 \(e^{+\gamma N}\)다. Soh v1 식 (6)은 현재 원고와 같은 음의 지수이고 식 (9), (13)의 선형항은 그 사전과 부호가 맞지 않는다. 사전 평균 count는 \(Lp_\gamma\)다. 폭을 바꾸고 사전 count \(M\)을 유지하려면 \(\gamma=\log[(L-M)/M]\)여야 한다. 현재 loss를 가상으로 \(\gamma\)까지 미분하면 정상점 조건은 \(Lp_\gamma=\mathbb E\sum_j m_j\)이다. 우변은 모델의 soft count다. 이를 생성 \(L_0^\star\)나 hard count로 바꿀 근거는 별도다. 같은 원자를 \(n\)개로 복제해 각 진폭을 \(a/n\)으로 나누고 gate 확률을 같게 두면 평균은 유지되고 독립 표본의 해당 분산 항은 \(1/n\)이 된다. 선택 KL과 hard count도 달라지므로 분산 항만으로 복제의 전체 손실 방향을 정할 수 없다. [Soh et al., v1 식 (6), (9)–(13)](https://arxiv.org/html/2509.06383v1)

**정밀도.** \(\beta\)를 고정했을 때 상수인 Gaussian 항은 공유 학습 \(\beta\)에서는 \(-d\log(\beta/2\pi)/2\)로 남는다. \(R=2\bar E/d\)라 두면 바닥값 위의 profile은 \(d\log R/2+\bar R_{\rm KL}\), \(\beta_{\rm batch}=1/R\)이다. 비교하는 batch들의 평균 \(R\)에 한 번 profile한 값은 Jensen에 의해 batch별 profile의 평균 이상이다. 위험 floor가 적용되면 이 log 비교와 구분한다. 구현은 \(\log\max(R,\epsilon)\)이므로 floor 아래에서 상수다. \(\beta\le1/\epsilon\)로 제한한 우도는 그 구간에서 여전히 \(R\)에 선형이다. 공유 beta의 무제한 학습은 모집단에서도 하한이 없을 수 있다. \(D=I,\ b=-t\mathbf1,\ m=\sigma(t),\ a=\operatorname{softplus}(x+t\mathbf1)\)에서 off 잔차는 \(O((1+t^2)e^{-t})\), on 잔차는 Gaussian 혼합의 지수적률로 \(O(e^{-2t})\)다. 정밀도를 총 stochastic risk의 역수에 \(d\)를 곱해 택하면 정규화 비용은 \(-\infty\)로 간다. 유한 \(\gamma\)의 KL은 유계다. 이는 허용된 모형족의 경로다. 관측 잡음이 양수여도 성립하며 Adam이 이 경로를 따른다는 증거는 없다. [loss 구현, 257–290행](../../../../src/sae_model.py#L257) · [기존 이론 감사 §1](../../vg-sae-theory-audit-20261201/THEORY_REVIEW_KO.md)

**물리 해석.** \(J_{ij}=\beta a_i a_jd_i^\top d_j\)는 입력별 조건부 Gram 상호작용이다. 고정한 나머지 모수에서 \(-\partial_\gamma\langle N\rangle=\operatorname{Var}_{p_c}N\). \(J\)의 대각을 0으로 두면 MF 헤시안은 \(\mathcal H=\operatorname{diag}(1/[m_j(1-m_j)])+J\)다. 안정 내부 가지에서 \(\chi_{\rm MF}=\mathbf1^\top\mathcal H^{-1}\mathbf1\). 한 가지 쓸 만한 충분조건은 \(\|J\|_{\rm op}<4\)다. 이때 \(\mathcal H\succeq(4-\|J\|_{\rm op})I\)이고 엔트로피의 경계 기울기 때문에 유한 field의 최솟값은 내부에서 유일하다. \(V_m=\operatorname{diag}(m_j(1-m_j))\), \(v=V_m^{1/2}\mathbf1\), \(\kappa=\|J\|_{\rm op}/4\)이면 \(\chi_{\rm MF}=v^\top(I+V_m^{1/2}JV_m^{1/2})^{-1}v\)여서 \(\sum_j(V_m)_{jj}/(1+\kappa)\le\chi_{\rm MF}\le\sum_j(V_m)_{jj}/(1-\kappa)\). 이때도 factorized variance와 반응은 일반적으로 다르다. 같은 \(\gamma\)가 외부에서 바뀌는 미분 가능한 모수 경로에서도 \(-\partial_\gamma\) 식에 \(\operatorname{Cov}(N,\partial_\gamma[\mathcal E-\gamma N])\)가 추가된다. 별개로 훈련한 hard mask에는 그 미분 자체를 가정할 수 없다.

공통 feasible set에서 전역 minimizer가 존재한다면 field가 커질수록 최적 **soft** count는 감소한다. 두 field \(\gamma_1<\gamma_2\)에서 \(\epsilon_i\)-optimal인 모델을 서로 대입해 두 최적성 부등식을 더하면 \((\gamma_2-\gamma_1)(N_2-N_1)\le\epsilon_1+\epsilon_2\). 사전 정규화는 같은 field의 비교에서 소거된다. 이 식은 hard threshold count의 순서를 주지 않는다. 예를 들어 \((.99,.49)\)와 \((.51,.51)\)은 soft count가 감소하고 hard count는 증가하는 두 네이티브 게이트다. 유한 \(L\)에서 양의 유한합 \(Z_c\)는 실수 field에 해석적이다. 근사 가지 전환, threshold 변화, finite-bank hole은 열역학적 극한과 구분한다. \(\beta\)의 단위는 입력 진폭의 역제곱이고 \(\beta\sigma^2\)와 \(\gamma\)는 무차원이다. 에너지 단위로 쓴 chemical potential은 \(-\gamma/\beta\)다. matched posterior에서 참 비트와 독립 posterior draw가 \(X\) 조건부 같은 법을 갖는 원리를 optimizer repeat에는 적용할 수 없다. [Jaynes, §II 식 (2-5)–(2-11)](https://bayes.wustl.edu/etj/articles/theory.1.pdf) · [Tubiana–Monasson, 식 (1)–(2), Figs. 3–4](https://arxiv.org/html/1611.06759v2) · [Hou–Huang, 식 (3), (5)–(6)](https://arxiv.org/html/1911.02344v2) · [Mandt et al., §3.2 가정 1–4](https://www.jmlr.org/papers/volume18/17-214/17-214.pdf)

**후속 대조의 범위.** 고정 진폭·직교 D의 matched BSC에서는 곱 사후가 정확하고 아핀 로짓이 이를 표현한다. 모집단 전역 ELBO의 초과 손실은 주변분포 KL과 사후 KL의 합이다. 기존 식별 증명은 iid binary, 양의 고정 진폭, sparse orientation을 갖는 모형족의 결과다. 알려진 두 원자에서 \(00\)과 \(11\)의 거리 대 noise 비 \(\lambda=\|d_1+d_2\|/\sigma\)를 유한하게 고정한 다른 대조는 count-changing ambiguity를 보여 준다. \(I\Subset(0,1/2)\)가 \([p(1-p),p]\)를 포함하고 진폭·사전·원점을 공급하며 \(v\sigma^2\)를 공동 전역 최적화할 때, \(\lambda>0\)인 극한 최적점은 \(p(1-p)<q_{\rm MF}<p\)에 있다. \(\lambda=0\)에선 \(q_{\rm MF}=p(1-p),v=1\). G1은 진폭 1, 직교성, iid prior와 등방 잡음 구조를 공급해 \(D,q,v\)를 학습했다. true D를 공급한 exact-mixture 대조와 다르다. G1의 4개 선택 그룹은 두 재사용 세계에서 성공했고 32개 converged starts 중 8개는 잘못된 해였다. G2의 4개 256-update 경로는 저장한 시점의 hard 결정을 유지했다. warm 시작 전의 정확도와 saturated gate 보존을 학습 복구로 쓸 수 없다. [이전 식별 증명 §5–6](../../vg-sae-theory-audit-20261201/IDENTIFICATION_PROOFS_KO.md) · [두 원자 proof package, 가정과 식 (1)](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-generative-reassessment-20261002/joint_global_sign_proof_20261002/PROOF_PACKAGE.md) · [G1](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-generative-20261002/RESULT.md) · [G2](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-native-retention-20261002/RESULT.md) · [Turner–Sahani, vEM 모수 학습 분석](https://doi.org/10.1017/CBO9780511984679.006)

10월 3일 terminal audit는 20/20 저장 구간과 남은 **연결성분별** 이미지 폭을 확인했다. 고정된 양의 crossover 16개 중 10개에서 finite-noise strict bracket 충분조건을 인증했고 \(\sigma=.05\)에서는 모두 미결이었다. Noiseless finite-beta/bias witness는 10/16의 float64 목적 감소, 나머지 6개는 해상도 미결이다. 양의 잡음의 all-class clean-risk 비교는 6/12이며 모두 \(\beta\sigma^2>1\)이었다. 10월 13일 matched \(\beta\sigma^2=1\)과 정확한 prior의 두 사례는 사전과 support를 고정한 **한 쌍**에서 amplitude의 관측 잡음 추종이 loss를 낮추고 hard 계수 NMSE를 올리는 결과다. 이 두 사례의 절대 NMSE 상한은 .000626이고 C2b의 .02는 별도 정책 개선량이다. Square noiseless nonnegative exact-risk-first 성질은 closure 또는 zero-risk 제약에 한정한다. Noisy local-flip/Stein geometry는 위험·KL·conditioning 전제가 필요하다. 현재 8,192-row 예산에서 generic SURE/MOM certificate가 통과 불능이라는 결과와 triple tensor 평균 반경의 하한은 해당 신뢰공식의 한계다. 20:43 감사의 원시 X 모멘트·사전 추정 양의 결과와 과완비 모집단 식별을 정보가 다른 대조로 보존한다. [10월 3일 결과 및 freeze 링크](../../vg-sae-colab-continuation-20261003/CONTINUATION_REPORT_KO.md) · [10월 13일 결과](../../vg-sae-colab-continuation-20261013/CONTINUATION_REPORT_KO.md) · [Matched 사전 계약](../../vg-sae-colab-continuation-20261013/MATCHED_AMPLITUDE_PROTOCOL.md) · [Matched source freeze](../../vg-sae-colab-continuation-20261013/MATCHED_SOURCE_FREEZE_v1.json) · [SURE 예산 정리](../../vg-sae-cross-model-continuation-20261013/FINITE_SAMPLE_BUDGET_OBSTRUCTION.md) · [10월 13일 후속 및 tensor 범위](../../vg-sae-cross-model-continuation-20261013/FOLLOWUP_20261013_KO.md)

## 3. C2a에서 검정할 선택 법칙

### 관측량과 대응

한 교사 세계의 고정 훈련 데이터, horizon, alignment split, 독립 seed의 reference bank 및 per-run 규칙에 조건을 건다. v1은 \(L=K_{\rm true}=16\)이고 train/align/select/test는 8192/2048/4096/8192행이다. 개발의 \(R=3\), 확증 계획의 \(R=5\)는 reference를 제외한 수다. 목표 \(t\)에서 근접한 **실제** checkpoint를 고른 각 whole fit의 native \(H_t(x,j)=\mathbf1[m_{tj}(x)>1/2]\)를 reference에 signed cosine으로 대응한다. 모집단에서는 새 입력 \(X\)와 균등 슬롯 \(J\)을 풀링하고 참 비트 \(T=S_J\)를 같은 좌표에 둔다. 맞춘 폭에서 \(q=\mathbb ET=q^\star\), \(\pi_t(x,j)=\Pr_{\rm fit}(H_t(x,j)=1)\), \(\rho_t=\mathbb E\pi_t\), \(U_t=\mathbb E[\pi_t(1-\pi_t)]\)다. \(\rho_t\)는 nominal \(t\)와 다를 수 있다. 유한 select panel에서는 이 기대를 패널 평균으로 바꾸고 참 비율을 \(q_B\)로 기록한다. \(E_{\rm joint}\)는 훈련 데이터와 optimizer의 합동 변화다. soft-total은 같은 좌표에서 \(\bar m(1-\bar m)=\overline{m(1-m)}+\overline{(m-\bar m)^2}\)이며 soft native density 축이 따로 필요하다. Soh의 \(\sigma_{\rm sel}\)는 데이터셋을 바꾼 전역 변수의 soft-total에 해당한다. 기존 input-axis paper-style 통계와도 구분한다. [APS §Density, eq:hard-uncertainty–eq:decomposition](../../../../tex/aps/apssamp.tex#L441) · [계획 A1–A5 및 BR](../../../EXPERIMENT_PLAN.md#L62) · [phase2_density.py, 69–89행](../../../../src/phase2_density.py#L69) · [Soh v1 식 (18)–(19), 부록 A–B](https://arxiv.org/html/2509.06383v1)

참 대응의 충분조건은 단위 참 원자의 최소 거리 \(s_*=\min_{i\ne j}\|d_i^*-d_j^*\|>0\) 및 양의 순열 가능성이다. 정렬 전 각 run·reference의 열별 최대 오차가 각각 \(u_r,u_0\)이면 \(2(u_0+u_r)<s_*\)에서 참 짝 거리 \(\le u_0+u_r\), 다른 짝 거리 \(\ge s_*-(u_0+u_r)\)다. 각 행의 유일한 최선이 참 짝이어서 signed Hungarian도 이를 고른다. 이 조건이 보장되지 않을 때 본 정리에 필요한 양은 마스크 혼동 \(\eta_t=\mathbb E_{X,J,{\rm fit}}|H_t^{\rm ref}-H_t^{*}|\)의 상한이다. 순열은 풀링한 \(\rho_t\)를 보존하고 \(|U_t^{\rm ref}-U_t^*|\le\eta_t\)다. \(|u(1-u)-v(1-v)|\le|u-v|\)와 조건부 평균의 Jensen으로 바로 따른다. 높은 cosine, 두 reference의 합의, 열 norm folding은 \(\eta_t\)를 인증하지 않는다. 중복·분할·dead slots를 버리면 estimand 자체가 달라질 수 있다. [정렬 구현 및 tie rule](../../../../src/phase2_density.py#L20) · [계획 A4](../../../EXPERIMENT_PLAN.md#L92)

### 오탐, 미탐, 이질성의 정확한 편차

정렬된 한 점의 아래 기호에서 \(t\)를 생략한다. \(\mu_c=\mathbb E(\pi\mid T=c)\), \(v_c=\operatorname{Var}(\pi\mid T=c)\), \(V=qv_1+(1-q)v_0\), \(e_+=\mathbb E[(1-T)\pi]\), \(e_-=\mathbb E[T(1-\pi)]\)다. \(e_\pm\)는 pooled 질량이다. \(\rho-q=e_+-e_-\)이고
\[
 U=\rho-\mathbb E\pi^2,\qquad 
 \rho(1-\rho)-U=q(1-q)(\mu_1-\mu_0)^2+V.
\]
따라서 원고의 \(f(\rho;q)\)에 대한 **정확한 부호 포함 식**은
\[
 \begin{aligned}
 U-f(\rho;q)&=\frac{2\rho e_+}{q}
                -\frac{e_+^2}{q(1-q)}-V,&\rho\le q,\\
 U-f(\rho;q)&=\frac{2(1-\rho)e_-}{1-q}
                -\frac{e_-^2}{q(1-q)}-V,&\rho\ge q.
 \end{aligned} \tag{1}
\]
첫 식은 \(\mathbb E\pi^2=(\rho-e_+)^2/q+e_+^2/(1-q)+V\)에서, 둘째는 \(1-H,1-T\)의 같은 식에서 나온다. 예컨대 아래쪽 오탐 상한 \(e_+\le a\), 이질성 상한 \(V\le v\)로부터 \(2\rho a/q+a^2/[q(1-q)]+v+\eta_t\)를 정렬된 curve의 보수적 오차 예산으로 쓸 수 있다. 위쪽에는 대응하는 \(e_-\)를 쓴다. 중앙 \(\rho=q\)에서도 \(e_+=e_-=e\)가 0일 필요는 없고 편차는 \(2e-e^2/[q(1-q)]-V\)다. 오탐·미탐과 이질성이 상쇄될 수 있으므로 작은 curve 잔차의 역으로 작은 선택 오류를 얻을 수 없다. 무오탐 아래의 \(\rho^2/(\rho-U)\le q\) 및 dual과, 양쪽 질량 상한으로 얻는 이전 부분식별 집합은 이 자유 척도 피팅과 별도다. [APS eq:heterogeneity](../../../../tex/aps/apssamp.tex#L499) · [기존 이론 감사 §5](../../vg-sae-theory-audit-20261201/THEORY_REVIEW_KO.md)

**양의 잡음에서의 필요조건.** 새 \(X\)를 읽는 참값 없는 게이트에는 \(\pi=\pi(X,J)\)다. \(\zeta(X,J)=\Pr(T=1\mid X,J)\), \(d_\mu=\mu_1-\mu_0\)로 놓고 조건부 제곱오차를 분해하면
\[
 V=\mathbb E[(\pi-\mu_0-d_\mu\zeta)^2]+d_\mu^2\,\mathbb E[\zeta(1-\zeta)] . \tag{2}
\]
비퇴화 Gaussian noise와 양의 두 비트 확률에서 두 조건부 밀도는 모든 \(x\)에서 양수다. 따라서 \(d_\mu\ne0\)이면 \(V>0\)이다. 높은 정확도의 근사 법칙은 가능하지만, 모집단에서 정확히 균일하고 판별력이 있는 두 부류의 성향은 불가능하다. 더구나 \(0<\rho\le q<1\), \(\mu_1\ge\mu_0\)인 아래쪽에서 \(0<e_+\le(1-q)\rho\)이며 (1)의 오탐 다항식은 그 범위에서 양수다. 양의 잡음에서 정확한 정규화 곡선 \(U=f\)를 관측한다면 \(V\)가 그 양의 항과 정확히 같아야 한다. 위쪽에서는 \(e_-\)에 같은 조건이 생긴다. 이 필요조건은 기존의 무오류 검정력 한계와 다르다. 작은 유한 패널의 오탐·미탐 0은 양의 잡음 모집단에 대한 증거로 따로 제한한다. [기존 Gaussian ROC 및 마스크 반례 §1–2](../../vg-sae-theory-audit-20261201/IDENTIFICATION_PROOFS_KO.md)

**native 구조에서 가능한 근사 법칙.** 고정한 signed 대응 아래 같은 잠재 슬롯을 읽는 공통 detector \(G_j(X)\)가 있고, 각 fit의 게이트가 off, detector, on 중 하나의 판정을 근사한다고 하자. \(P({\rm on})=a_t\), \(P({\rm detect})=b_t\)의 슬롯별 편차도 허용한다. \(L^1(X,J)\)에서 실제 반복 성향과 \(a_t+b_tG_j(X)\)의 차이 상한을 \(\Delta_t\)라 두면
\[
 \|\pi_t-(a_t+b_tT)\|_1\le \Delta_t+b_t\Pr(G_J\ne T).
\]
여기서 \(\Delta_t\)는 타입 확률의 슬롯별 편차와 각 fit의 실제 gate가 해당 타입 판정을 뒤집는 확률의 합으로 상한할 수 있다. 이상적으로 아래쪽 \(a_t=0\), 위쪽 \(a_t+b_t=1\)이고, 이 조건의 위반량은 각각 \(a_t\)와 \(1-a_t-b_t\)를 더해 처리한다. \(f\)와 \(u(1-u)\)가 각각 density와 propensity에서 1-Lipschitz이므로 해당 오차 합의 두 배가 \(|U_t-f(\rho_t;q)|\)의 상한이다. 이 조건은 작은 오탐·미탐과 이질성을 동시에 허용하고 분기 경계를 조금 넘겨도 성립한다.

이 조건은 native affine 게이트로 표현할 수 있다. 직교 binary 교사의 고정 투영 \(G_j=\mathbf1[d_j^{*\top}(X-b^*)>1/2]\)에서는 detector 오차가 \(\Phi(-1/(2\sigma))\)다. 일반 유닛 \(D_*\)에서는 교차 토글의 projection 오차를 별도로 통제해야 한다. 예를 들어 \(\Pr(|d_j^{*\top}(X-b^*)-T|\ge1/2)\)가 직접 상한이다. 같은 firing 확률의 슬롯 중 정확히 \(k\)개를 전체 fit에서 골라 detector를 남기고 나머지를 끄면 각 fit의 모집단 밀도는 \((k/L)\mathbb EG_J\)로 같다. 상단은 \(k\)개를 항상 켜고 나머지에 detector를 남긴다. 상수 부호의 로짓과 detector의 affine 로짓 모두 native \(m>1/2\)로 표현된다. 이전 whole-fit off/complete switching은 개별 run의 density가 달라 v1 coverage를 줄 수 없었고, 여기서는 슬롯 수 균형이 그 장애를 피한다. 균형 subset의 표현 예는 기존 반례에도 있다. 여기서 새로운 계산은 아래의 유한 반복 오차다. 이 구성의 밀도는 유한 단계이므로 v1의 11점 coverage에는 별도 조건이 필요하다. 실제 Adam이 이러한 타입이나 요건을 만든다는 결론은 없다. 활용 방법은 고정한 bank의 반응에 대해 오라클 평가자가 양쪽 오류·이질성·대응과 판정 여유를 측정하고 사전 한계를 넘는 경우 이 가설을 기각하는 것이다. 생성 label은 selector 입력에 들어가지 않는다. [기존 restricted three-state 유도와 한계](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-cloud-20260930/SELECTION_MECHANISM_BRIDGE_INDEPENDENT_REVIEW_20261001.md) · [soft-total의 별도 \(\beta\to\infty,\ \beta\sigma\to0\) 대조](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-cloud-20260930/SOFT_TOTAL_SELECTION_LIMIT_PROPOSED_20261001.md)

이 구성은 동시에 거짓 양성의 이유를 좁힌다. \(r=\mathbb E G_J\)로 놓으면 타입 오차가 0인 곡선은 정확히 \(f(\rho;r)\)다. 가우스 관측을 쓰는 위 detector도 일반적으로 \(r\ne q\)다. 두 오류 질량의 차 \(|r-q|=|\Pr(G=1,T=0)-\Pr(G=0,T=1)|\)를 제한하는 근거가 있어야 구별된다. 반대로 모든 fit이 같은 레퍼런스 판정 \(G\)에 수렴하면 \(U_t\le\mathbb E|\pi_t-G|\to0\)다. 이 부등식은 각 셀에서 \(G=0\)이면 \(\pi(1-\pi)\le\pi\), \(G=1\)이면 \(\le1-\pi\)로 증명된다. 레퍼런스 로짓의 경계에서 거리 \(\epsilon\) 이내인 입력과 그 밖에서 로짓 오차가 \(\epsilon\) 이상인 입력의 확률로 우변을 상한할 수 있다. 일관된 복원이 더 많은 seed 변동을 만들어야 한다는 가정은 정반대의 경우에 깨진다. 이를 별도 obstruction으로 실어도 된다. 20:43 감사의 더 강한 동일 전체 mask-law 반례는 학습 알고리즘까지 동일 결과를 보장한다는 주장을 포함하지 않는다. [기존 동일 법칙 구성](../../vg-sae-theory-audit-20261201/IDENTIFICATION_PROOFS_KO.md)

### 반복 표본, 평가 패널, coverage의 조건

reference와 alignment panel을 고정해도 목적 \(t\)별로 추정하는 repeat law를 밝혀야 한다. 예를 들어 \(C_{rt}^A\)를 run \(r\)의 align-only tolerance 통과라 두자. 사전 고정 rule로 seed별 bank, checkpoint 및 정렬을 각각 얻고 다른 repeat를 보지 않으면, \(\bigcap_r C_{rt}^A\)에 조건을 걸 때 같은 \(t\)에 대한 fit 함수는 iid인 **align-eligible** 법을 갖는다. 조건은 run별 사건으로 곱분해된다. reference의 통과는 이미 고정한 조건이다. shared-data 효과는 데이터에 조건을 걸어 처리한다. 특정 \(t\)의 \(c_t=\Pr(C_{rt}^A)\)라면 reference가 가능한 때 그 점의 모든 run 공통 coverage 확률은 \(c_t^R\)다. 예를 들어 7점 통과 확률은 \(\sum_t\mathbf1_{\rm ref\ passes}(t)c_t^R/7\) 이하이며 drift·dedup은 이 상한을 줄일 뿐이다. 여러 \(t\) 또는 horizon의 은행은 같은 seed를 공유하므로 이들의 통과 확률을 독립으로 곱할 수 없다. 반복을 늘리면 오차 추정은 개선될 수 있지만 common coverage는 줄 수 있다.

선택 panel의 drift나 관측된 전체 retained grid까지 조건에 넣으면 위 iid와 fresh panel을 한꺼번에 가정할 수 없다. 처리법은 \(t\)마다 align-only 통과를 조건으로 정리를 적용한 다음, **사전 명시한 모든 \(t\)**에 오류를 합산하고 drift와 dedup으로 남긴 부분집합에 적용하는 것이다. “보고하며 잘못됨” 사건을 제어하며 보고가 드문 세계에서 “보고했다는 조건 아래 같은 명목 확률”을 주지는 않는다. Select panel까지 고정하고 run별 drift 통과에 조건을 거는 방법은 그 패널을 사용한 별도 절단 repeat law의 불편 추정만 준다. Coverage를 무시한 모든 fitted bank에 대한 가설을 쓰고 싶다면, 실패한 run의 nearest checkpoint까지 정의하고 \(\xi_t=\Pr((C_{rt}^A)^c)\)를 따로 통제한다. 혼합분포 항등식으로 두 법 사이 \(|\Delta\rho_t|,|\Delta U_t|\le \xi_t\)다. 이 차이는 단순한 Monte Carlo 오차가 아니다. \(C_{rt}^A\)는 per-run 선택·적응을 포함하므로 가정을 사전 고정 seed/run 설계와 대조해야 한다. [구현 analyze_bank, 182–221행](../../../../src/phase2_density.py#L182) · [bridge provenance/seed 검사](../../../../scripts/analyze_phase2_bridge.py#L142)

고정된 패널에서 corrected \(U\)는 whole-fit pairs의 U-statistic이다.
\[
 \widehat U_t=\frac{1}{\binom R2}\sum_{r<s}\frac{1}{2BL}
       \sum_{i,j}|H_{r,ij}-H_{s,ij}| .
\]
각 셀에서 \(k\)번 켜졌을 때 불일치 pair가 \(k(R-k)\)개다. 독립 fit 두 개의 기대 kernel이 \(\pi(1-\pi)\)라서 이 식과 \(\widehat\rho_t\)는 패널의 \(U_{t,B},\rho_{t,B}\)에 불편이다. 교환가능하지만 종속인 repeats는 같은 셀의 pair 공분산을 \(U\)에서 뺀 값을 추정한다. 같은 학생 모형 안의 \(BL\)개 bit나 \(\binom R2\)개 pair를 독립 복제로 셀 수 없다.

예를 들어 \(K_T\)개 사전 target과 \(\ell=\log(10K_T/\alpha)\)를 둔다. 다음 오차가 공동으로 실패할 확률은 \(\alpha\) 이하다. 해석은 위의 align-only 조건별 실패 사건을 합산한 것이다.
\[
 \begin{array}{ll}
 |\widehat\rho_t-\rho_{t,B}|\le \sqrt{\ell/(2R)},&
 |\widehat U_t-U_{t,B}|\le \tfrac12\sqrt{\ell/(2\lfloor R/2\rfloor)},\\
 |\rho_{t,B}-\rho_t|\le\sqrt{\ell/(2B)},&
 |U_{t,B}-U_t|\le\tfrac14\sqrt{\ell/(2B)},\qquad
 |q_B-q|\le\sqrt{\ell/(2B)} .
 \end{array} \tag{3}
\]
첫 두 식은 고정된 panel의 독립 whole fits에 적용한다. 첫 평균은 \([0,1]\), pair kernel은 \([0,1/2]\)다. 모든 반복 순열에서 겹치지 않는 \(\lfloor R/2\rfloor\)개의 pair 평균을 내면 같은 U-statistic이므로, 지수함수의 Jensen과 독립 pair의 Hoeffding으로 두 번째 경계를 얻는다. 아래 세 식은 독립 **입력 행**의 조건부 기댓값을 평균한다. 각 행의 true count fraction과 \(\rho\)의 값 범위는 \([0,1]\), \(U\)는 \([0,1/4]\)다. 참 비트의 \(BL\) 독립은 지정 iid 생성기의 \(q_B\)에는 쓸 수 있고 학습한 hard mask에는 일반적으로 쓸 수 없다. \(R=5\)에서 이 worst-case 반경은 작은 q 오차의 확인 근거가 되기 어렵다. 한 seed가 전체 패널을 켜고 끄는 경우 \(B\)를 늘려도 R개의 독립 랜덤 결과만 얻는다. 반복 bootstrap과 대체 reference는 민감도 기록으로 유지한다. [Hoeffding (1963), Thm. 2 및 §5a 식 (5.3)–(5.7)](https://userpages.cs.umbc.edu/lomonaco/f08/643/hwk643/Hoeffding.pdf#page=13)

\(R/(R-1)\)는 ordinates를 보정한다. abscissa까지 추정한 비선형 피팅이나 \(q_B\)에서 \(q^\star\)로의 차이는 남는다. 고정 panel에서 \(\widehat\rho_t\)가 a.s. 아래쪽 같은 branch에 있으면, 이상적 \(U_{t,B}=f(\rho_{t,B};q_B)\)에서도
\[
 \mathbb E[\widehat U_t-f(\widehat\rho_t;q_B)]
 =\operatorname{Var}(\widehat\rho_t)/q_B.
\]
위쪽은 분모 \(1-q_B\)다. 이는 각 branch가 오목한 이차식이기 때문이다. \(d_r=(BL)^{-1}\sum H_{r,ij}\)라 쓰면 distinct pairs 평균 \(\binom R2^{-1}\sum_{r<s}d_rd_s=\widehat\rho_t^2-s_d^2/R\)가 \(\rho_{t,B}^2\)에 불편이다. branch가 사전에 정해진 경우의 bias 진단에 활용할 수 있다. 학습된 q로 branch를 정한 피팅에 이 보정을 그대로 대입하지 않는다. \(f\)는 \(q\)에서도 1-Lipschitz라서 panel에서만 증명한 raw 식에는 \(|q_B-q^\star|\)를 더한다. \(q_B=0,1\)은 부류 분석의 경계 사례다. 이를 평균 입력별 template로 바꾸는 것도 일반적으로 성립하지 않는다. 모든 행이 아래쪽이라면 pooled \(f\)와 행별 \(f\) 평균의 차이는 \(\bar q\operatorname{Var}_{q_i\text{-가중}}(\rho_i/q_i)\)다. \(q_i=0\)인 행은 이 가중분포에서 제외한다. 이는 \(\mathbb E[\rho_i^2/q_i]-(\mathbb E\rho_i)^2/\bar q\)를 정리한 것이다. 위쪽은 보완변수로 같다.

부류 내 성향 분산은 작은 \(R\)에서 naive \(\bar H\) 분산으로 추정하면 반복오차를 함께 세게 된다. 오라클 평가에서 \(A_{r,c}\)를 \(T=c\)인 셀의 run별 평균이라 두고, distinct repeat 쌍마다 \(\overline{H_r H_s}_{\,c}-A_{r,c}A_{s,c}\)를 평균하면 고정 패널의 \(v_c\)에 불편이다. 각 항의 기대가 \(\mathbb E(\pi^2\mid T=c)\)와 \(\mu_c^2\)이기 때문이다. 빈 부류는 미평가로 남긴다. 이 진단에도 (3)과 같은 whole-fit 불확실성과 사전 target의 공동 오차를 적용한다. 부류 평균이 맞아도 (1)에 허용한 \(V\)가 작다는 결론은 따로 얻어야 한다.

**균형 subset 기전 아래에서는 더 작은 반복 오차를 증명할 수 있다.** 앞의 구성에서 각 fit이 균등하게 뽑은 \(k\)-subset \(A_r\)를 쓰고 \(G_j\)의 모집단 빈도가 모든 슬롯에서 \(r_0\)로 같다고 하자. 이 조건을 align-eligible 법에 요구한다. \(c=k/L\)다. 새 입력을 먼저 평균한 below-branch pair kernel은 \((r_0/L)(k-|A_r\cap A_s|)\)다. 하나의 subset을 고정해도 교집합 평균은 \(k^2/L\)로 일정하므로 한 fit을 공유하는 pair 사이의 공분산이 0이다. 교집합은 hypergeometric이고 분산은 \(L^2c^2(1-c)^2/(L-1)\)이다. 이는 한 subset의 \(k\)개 원소에 대해 표본 포함 확률 \(k/L\), 두 원소의 동시 포함 확률 \(k(k-1)/(L(L-1))\)을 더해 얻는다. 따라서 이 이상적인 population-in-\(X\) U-statistic은
\[
 \mathbb E\widehat U^\circ=r_0 c(1-c),\qquad
 \operatorname{Var}(\widehat U^\circ)
 =\frac{r_0^2c^2(1-c)^2}{(L-1)\binom R2}.
\]
위쪽은 \(r_0\)를 \(1-r_0\)로 바꾸면 같다. 각 fit의 모집단 density도 고정이다. 표집된 fit bank에 조건을 걸고 새 입력 행을 평균하는 표본오차는 kernel 범위 \([0,1/2]\)의 Hoeffding으로 더할 수 있다. 실제 bank와 이 기전이 같은 패널 위에서 전체 fit 단위로 결합되어 평균 Hamming 차이가 \(\bar d\)이면, 두 \(\widehat U\)와 두 \(\widehat\rho\)의 차이는 각각 \(\bar d\) 이하다. 각 pair의 삼각부등식에서 한 fit이 \(R-1\)번 나오는 것을 세면 된다. Chebyshev와 결합하면 균형과 \(\bar d\)가 독립 근거로 제한된 경우 (3)보다 날카로운 오차 예산을 얻는다. 이것은 좌표의 독립을 가정해서 얻은 결과가 아니다. 현재 v1의 Adam bank에 균등 subset 법이나 결합오차 상한을 확인한 기록은 없다.

### 자유 척도와 절편을 둔 profile 정리

남은 점을 실제 select density \(x_1<\cdots<x_n\)으로 정렬한다. 참 \(0<q<1\)와 모든 admissible 후보 사이에 세 점씩 공통으로 남는 조건은 \(x_3<q<x_{n-2}\) 및 모든 후보가 그 구간 안에 있는 것이다. 7점 gate, density dedup, 양쪽 3점은 v1의 그대로인 운영 조건이다. 이 정리에는 또한 \(q\) 근처의 실제 grid 후보 \(q_g\), \(h=|q_g-q|\), \(A_0>0,b_0\ge0\)와 기준 \(g_0(x)=A_0 f(x;q)+b_0\)가 필요하다. 정규화된 식 (1)을 사용하면 기준은 \(A_0=1,b_0=0\)이다. 별도의 관측 모형이 양의 attenuation과 offset을 뒷받침하면 그 값을 쓸 수 있다. 데이터가 자유 scale과 baseline을 추정한다는 사실은 그 관측 모형을 공급하지 않는다.

관측된 ordinate 벡터 \(y\)가 \(\|y-g_0\|_2\le e\)라 하자. 예를 들어 각 성분 \(e_t\)를 (1)의 선택 오차와 정렬 \(\eta_t\), (3)의 두 \(U\) 오차, \(A_0\)를 곱한 두 density 오차의 합으로 두고 \(e=(\sum e_t^2)^{1/2}\)를 취한다. 절단 전 법이나 유한패널 truth를 쓴 가정이면 위에서 구한 해당 항을 더한다. 이 합은 \(f\)의 두 변수에 대한 1-Lipschitz 성질에 따른다. 각 branch에서 \(\partial_q f\)는 \(\rho^2/q^2\) 또는 \(-(1-\rho)^2/(1-q)^2\)이며 절댓값이 1 이하다. branch 경계에서 함수가 연속이다. 실제 grid 안의 nearest admissible \(q_g\)와의 간격을 사용하며 무조건 반 스텝으로 두지 않는다.

\(D_L,D_R\)를 각각 가장 작은 세 점과 가장 큰 세 점에서 취한 2차 divided difference의 선형 연산자로 두자. 세 점 \(x_i\)의 가중치는 \(1/\prod_{j\ne i}(x_i-x_j)\)다. 이 연산자는 상수와 선형항을 없애고 이차항의 계수를 반환한다. 따라서 \(g=A f(\,\cdot\,;u)+b\)에서 \(-D_Lg=A/u,\ -D_Rg=A/(1-u)\). \(S_0=A_0/q+A_0/(1-q)\)라 두면 모든 admissible \(u,A,b\)에
\[
 S_0|u-q|
 \le \|(1-u)D_R-uD_L\|_2\ \|g-g_0\|_2 .
 \tag{4}
\]
증명은 \(((1-u)D_R-uD_L)g=0\), 같은 연산자를 \(g_0\)에 적용한 값이 \(S_0(u-q)\)인 점이다. NNLS profile의 최솟값은 \(q_g,A_0,b_0\)를 대입해 \(\|y-\widehat g\|_2\le e+A_0\sqrt n\,h\)로 상한한다. (4)와 삼각부등식을 합치면
\[
 |\widehat q-q^\star|
 \le \frac{\max(\|D_L\|_2,\|D_R\|_2)}{A_0/[q(1-q)]}
              (2e+A_0\sqrt n\,h). \tag{5}
\]
\(q_B\)에 직접 적용했다면 이 bound에 \(|q_B-q^\star|\)를 더한다. 좌우 두 곡률의 비가 location을 정하므로 단순한 “RSS 최소가 하나”보다 강한 분리 결과다. 세 점이 뭉치면 차분 가중치가 커지고, \(A_0\)가 작으면 bound가 약해진다. \(q\)가 bracket 밖이거나 admissible grid가 비면 이 보장은 적용되지 않는다. \(A_0=0\)에서는 모든 \(q\)가 같은 상수 곡선을 허용한다. v1의 near-optimal set 전체에 \(\|y-g\|\le\sqrt{\mathrm{SSE}_{\min}+0.05\,\mathrm{SST}}\)를 넣어 같은 위치 오차를 제어할 수 있지만, 연결성을 자동 보장하지 않는다. 작은 잔차·좁은 profile은 주어진 오차 예산과 표본에 대한 위치 정보다. (1) 또는 별도의 의미 연결이 없으면 \(\widehat q\)가 \(q^\star\)에 가깝다는 과학적 보장은 없다. [APS §Profile fit, App. Density protocol](../../../../tex/aps/apssamp.tex#L518) · [개발 구현 fit_shape](../../../../src/phase2_density.py#L92)

실패를 구분해 보고할 지표는 run별 native range와 target별 fill distance, 공통 통과 확률 또는 비율, 좌우 3점 차분의 크기, finite-repeat 변동, 그리고 오라클 평가의 (1)이다. 직교 range 바깥 문제와 random 내부 gap 문제의 원인이 달라 무조건 midpoint를 반복하는 접근은 약하다. Basic grid를 바꾸는 새 개발판에서는 양쪽 range와 내부 빈 구간에 대해 서로 다른 사전 제한을 정한다. 각 run의 actual target–bank 거리가 tolerance에서 충분한 여유를 가지면 독립 align 오류보다 큰 그 여유로 coverage를 이전할 수 있다. 기본 유한 bank는 후보를 먼저 고정한 뒤 동시 오차 규칙을 적용한다. 동일 align panel로 adaptive field를 고른 경우에는 사전에 가능한 전체 후보를 통제하거나 새 패널로 밀도를 확인해야 한다. 기존 4k midpoint는 8k를 보고 덧붙이지 않았으며, 저장 결과에서 그 차이를 보존한다. [PRIMARY_COVERAGE_CHECK, 두 장애](../../vg-sae-cloud-20260930/PRIMARY_COVERAGE_CHECK.md) · [계획 A3, BR2, BR5](../../../EXPERIMENT_PLAN.md#L82)

## 4. C2b는 별도의 all-world 정책 정리다

각 world의 각 repeat에서 동일한 bank의 후보 \(j\)를 평가한다. Teacher-aligned effective hard coefficient의 모집단 NMSE를 \(L_{wr}(j)\), 각 repeat의 select hard-MSE 선택을 \(b_{wr}\), 추정 밀도에서 실제 선택한 후보를 \(d_{wr}\)라 쓰자. \(I_w=1\)은 추정이 보고되고 모든 배포 run에 checkpoint가 있을 때다. \(*\)는 같은 bank의 repeat별 recovery oracle이다. \(D_w,B_w,O_w\)는 각각 그 후보들의 repeat-average loss다. 논문의 정책과 비교값은 다음 항등식을 만족한다.
\[
 \begin{aligned}
 {\rm Gain}_{\rm MSE}
     &=\mathbb E_w[I_w(B_w-D_w)],\\
 {\rm Regret}
     &=\mathbb E_w[I_w(D_w-O_w)+(1-I_w)(B_w-O_w)] .
 \end{aligned} \tag{6}
\]
Abstention·coverage missing에서 정책은 같은 fallback을 실행하므로 paired 차는 0이다. 여기의 기대는 세계 수준이며, 보고된 세계에서의 평균에 확률 \(P(I_w=1)\)을 곱하지 않고 전체 개선량으로 쓰면 안 된다. Test loss로 \(*\)를 고르는 oracle은 유한 test와 bank의 descriptive lower benchmark다. 같은 world의 같은 oracle은 paired regret 차에서 소거된다. 추정 보고와 deployment coverage는 각각 기록한다. [계획 A6, P2-B](../../../EXPERIMENT_PLAN.md#L131) · [APS §Profile fit and abstention](../../../../tex/aps/apssamp.tex#L529)

**밀도 오차가 회복 위험을 제한하는 충분조건.** 일대일 대응과 단위 truth amplitude에서, 한 후보의 pooled error 질량을 \(e_\pm\), effective amplitude를 \(a\), count fraction을 \(\rho\)라 쓰자. \(\rho-q=e_+-e_-\)을 이용하면 정확히
\[
 L_{wr}(j)=
 \frac{|\rho-q|+2\min(e_+,e_-)+\Delta_a}{q},\quad
 \Delta_a=\mathbb E[(1-T)H(a^2-1)+TH(a-1)^2].
 \tag{7}
\]
분자는 false-negative의 1, false-positive의 \(a^2\), true-positive의 \((a-1)^2\)을 합친 것이다. \(\Delta_a\)는 signed correction이다. 따라서 align-to-population 오차 상한 \(z\), 배포 tolerance \(\delta(\hat q)\), (5)의 \(\varepsilon_q\)가 있으면 배포 모델의 \(|\rho-q|\le z+\delta(\hat q)+\varepsilon_q\). 실제 배포에 쓰일 후보들에 대해 \(\min(e_+,e_-)\le l\), \(\Delta_a\le h_a\)도 동시에 성립할 때 \(D_w\le u_w=(z+\delta+\varepsilon_q+2l+h_a)/q\)다. Curve에서 반복 평균한 (1)만으로는 특정 배포 후보에 이 상한을 이전할 수 없다. nearest 선택 전에 유한 후보 bank에 대해 동시에 증명하거나, 선택 절차 전체에 대한 별도 상한이 필요하다. 특히 \(a\)가 매우 작은 false-positive는 hard count를 늘리고 계수위험을 거의 늘리지 않는다.

MSE 선택의 \(B_w\)에는 각 repeat의 \((q-\rho_{b})_+/q\) 평균을 하한 \(g_w\)로 쓸 수 있다. 미탐 하나의 제곱손실은 1이기 때문이다. False-positive의 진폭에 대해 \(a\ge a_{\min}>0\)이라는 하한이 확보된 경우, \(\min(1,a_{\min}^2)|\rho_b-q|/q\)도 하한이다. 좋은 근거 사건 \(G_w\)에서 \(D_w\le u_w,\ B_w\ge g_w\), 그 밖에서 \(D_w-B_w\le M_w\)인 유한 위험 envelope가 있다고 하면 (6)은
\[
 {\rm Gain}_{\rm MSE}\ge
 \mathbb E[I_w\mathbf1_{G_w}(g_w-u_w)]
 -\mathbb E[I_w\mathbf1_{G_w^c}M_w].
 \tag{8}
\]
Regret의 배포 항은 \(O_w\ge0\)이므로 같은 \(u_w\)로 상한한다. Fallback의 \(B_w-O_w\)는 별도 항으로 남는다. 이 sufficient margin은 \(\hat q=q\)만으로 따라오지 않으며 반증 가능하다. 예컨대 같은 mask, decoder, native density를 갖는 두 후보의 softplus 상수 진폭을 각각 1과 \(A\)로 두면 template 관측량은 같다. \(A\)인 후보가 native checkpoint tie에서 이기고 support가 양의 빈도를 가지면, 그 후보의 NMSE와 같은 bank의 regret는 \(A\)와 함께 무한히 커질 수 있다. 원래 matched-precision 사례는 이 논리를 작은 유한 실수 변화로 뒷받침한다. [10월 matched-amplitude 보고](../../vg-sae-colab-continuation-20261013/CONTINUATION_REPORT_KO.md)

**C1과 연결하려면 위험을 올바른 공간에서 제한한다.** \(X=Y+\sigma Z\), \(Y=b^*+D_*S\)라 두고, \(C\)를 full clean stochastic squared risk, \(J_{\rm KL}\)을 selector KL, \(f_{\rm rec}(X)\)를 smooth mean reconstruction이라 하자. Gaussian 정규화 상수를 뺀 fixed-\(\beta\) 목적은
\[
 G=\tfrac{\beta}{2}C+J_{\rm KL}
   +\beta\sigma^2\bigl(d/2-\mathbb E\operatorname{div} f_{\rm rec}\bigr).
\]
\(Y\) 조건부 Gaussian 부분적분으로 얻으며 stochastic variance는 양쪽에 같다. 고정 유한 affine sigmoid/softplus는 Gaussian mixture에서 도함수의 적분 가능성을 만족한다. 학습 precision이 \(\sigma^{-2}\)임을 가정할 수 없고, hard readout의 jump에는 경계항이 생긴다. 이 식은 관측값의 작은 loss에서 \(C\)가 작다는 결론을 내려면 response를 따로 제어해야 함을 보여 준다.

Square full-rank의 기존 계수 경계에 더해, overcomplete에도 조건부로 쓸 수 있는 완화가 있다. 단위 열에서 \(|H_j-m_j|^2\le m_j(1-m_j)\)이므로 \(\|D[(H-m)\odot a]\|\le\|D\|_{\rm op}\sqrt{V_a}\), \(V_a=\sum_j a_j^2m_j(1-m_j)\)다. 이를 mean clean residual과 합치고 Cauchy–Schwarz를 쓰면 hard **출력** 위험이 \((1+\|D\|_{\rm op}^2)C\) 이하이다. 정렬 후 \(\kappa_s=\inf_{\|v\|_0\le s,\|v\|=1}\|Dv\|>0\)이면 \(\|H\odot a-S\|_0\le s\) 사건에서 \(\kappa_s\)로 계수 위험을 제어할 수 있다. 해당 사건의 제곱 계수위험 기댓값 상한은
\[
 \kappa_s^{-2}
 \left(\sqrt{(1+\|D\|_{\rm op}^2)C}+\|b-b^*\|
               +\|D-D_*\|_{\rm op}\sqrt{Lq}\right)^2.
\]
점별 \(D(H\odot a-S)\)에 clean 출력 잔차, bias와 dictionary 오차를 대입하고 \(L^2\) Minkowski를 적용했다. 나머지 사건의 계수위험을 따로 더해야 한다. Bernoulli 생성이 hard support union 크기의 상한을 자동으로 주지 않으며 \(K>d\)에서는 global \(\kappa_K>0\)가 불가능하다. 이 충분조건에 필요한 \(C\)·geometry가 작다는 실제 bank 증거가 없으므로, (7)–(8)이 현재 정책 가설을 더 직접적으로 검사한다. [Stein (1981), Lemmas 1–2, Thm. 1](https://www.stat.yale.edu/~hz68/619/Stein-1981.pdf#page=2) · [Tibshirani, §5 discontinuous Stein formula](https://arxiv.org/pdf/1402.1920) · [기존 average-risk/margin bridge](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-cloud-20260930/AVERAGE_RISK_MARGIN_BRIDGE_20261001.md) · [Nelson et al., Thm. 3.6](https://arxiv.org/pdf/2605.31245)

유한 test NMSE는 동일한 양의 truth denominator를 사용한 ratio-of-sums다. 모집단 (7)과 test의 평가를 동일시하지 않는다. 예를 들어 고정 후보의 슬롯별 제곱 계수오차를 평균한 행별 값이 \([0,M]\)에 들고 test rows가 독립이면, 분자·분모 행 평균 오차 \(\epsilon_N,\epsilon_D\)에서 \(|\widehat L-L|\le(\epsilon_N+L\epsilon_D)/(q-\epsilon_D)\) (\(\epsilon_D<q\))다. 유한 test oracle도 제어하려면 후보 전체에 적용한다. Gaussian 입력과 무제약 affine softplus에서는 유한 진폭 상한에 별도 가정이 필요하다. 그 가정이 없으면 모멘트 조건에 맞는 오차 경계를 써야 한다. 분모 0이나 비유한 값은 evaluator failure다. 기존 paired world bootstrap은 이 예비 수식과 별개이며 cell당 여섯 세계의 power를 인증하지 않는다.

## 5. 같은 정보의 대조와 검증 순서

1. **먼저 측정한다.** BR의 basic \(E_{\rm opt}\)+hard를 원래 판정으로 보존한다. 다음 개발판을 정당화하려면 실제 native range, 국소 fill distance, 정렬·드리프트와 profile separation을 앞에 둔다. 현재의 grid 변경은 새 버전과 horizon 검토를 요구한다. 이미 mechanism에 쓴 world 31001은 untouched가 아니다. 측정 구간이 닫히면 q 효과 검정에 진입할 근거가 없다. Common-field soft나 extended 결과는 challenger로 남긴다.
2. **가설을 관측보다 먼저 고정한다.** (1)의 양쪽 errors와 \(V\), 또는 balanced detector 기전의 mismatch·반복 의존 상한을 적고, 사전 정의한 점별 오차 예산을 (5)의 목표 오차로 이전한다. Evaluator-only truth correspondence를 함께 보고한다. 오라클에서만 식이 맞거나 profile bound가 넓으면 해당 범위의 C2a 가설을 좁힌다. 양호한 \(\hat q\)를 보고 나서 허용 \(V\), \(\eta_t\)나 후보 셀을 조정하면 설명적 결과로 분류한다. Select inputs에서 realized \(q_B\)와 모집단 \(q^\star\)를 함께 기록한다. 보고율 80%, 보고한 q의 median relative error 20% 이내, 전체의 report-and-within-20% 70%, 셀별 4/6이라는 계획의 C2a 판정을 유지한다.
3. **정책과 기전을 비교한다.** 동일한 전체 bank와 split, 예산으로 reconstruction-only, \(c_{\rm dec}\), raw-\(U\) 최소, \(V_{\rm post}\) peak, 균일 control, descriptive oracle를 보존한다. Bank를 공유하는 것이 개별 비교군에 coverage나 alignment 비용까지 같다는 뜻은 아니므로 시간·추론·실패도 드러낸다. \(c_{\rm dec}\)는 v1의 생성 toy 최소값 기준이며 논문 원문의 LM elbow와 구별한다. Main 진입 시 RI-L1 작은 paired bank에 같은 선택법을 적용한다. TopK·JumpReLU·Gated·BatchTopK를 쓸 경우 SAELens pin, norm folding, threshold 단위, 실제 native count와 upstream 편차를 밝힌다. TopK의 구조적 grid ineligibility는 VG의 비교 우위로 세지 않는다. C2b의 .02 개선과 paired 95% CI 상한 \(<0\), \(c_{\rm dec}\) 비열등성 상한 \(\le .02\)는 (8)에 맞춰 별도 판단한다. 정확도만 지지되면 count가 복원으로 이전되는 가설이 열린 상태다. 회복만 지지되면 heuristic 효용으로 쓴다.
4. **추가 정보의 값을 확인한다.** 같은 binary bank에서 입력 index를 repeat별로 섞으면 per-run density와 slot별 firing rate가 보존된다. 그러면 원래 \(\widehat U\)와 shuffle 평균 차이는 같은 입력에서 본 교차 repeat covariance의 \(-2/[L R(R-1)]\) 배를 모든 \(j,r<s\)에 합친 값이다. 두 마스크의 입력평균을 \(p_{rj},p_{sj}\)라 하면 원래 불일치 확률의 교차항 \(2\overline{H_{rj}H_{sj}}\)가 \(2p_{rj}p_{sj}\)로 바뀌기 때문이다. 이 대조는 입력별 공유 판정의 기여를 보여 주며 판정의 진실성을 인증하지 않는다. 별도 동일 정보 대조로 distinct triple의 factorial moment를 쓸 수 있다. 두 부류 성향이 일정하고 \(\mu_1>\mu_0\)인 가상의 모형에서 \(m_k=\mathbb E\pi^k\), \(v=m_2-m_1^2>0,\ c=m_3-3m_1m_2+2m_1^3\)라 두면 \(v=q(1-q)d_\mu^2,\ c=q(1-q)(1-2q)d_\mu^3\), 따라서 \(q=(1-c/\sqrt{c^2+4v^3})/2\)다. 이질성은 \(m_k\)에 최대 \(k(k-1)V/2\)의 편차를 낸다. \(u^k\)의 Taylor 전개에서 부류 안 선형항의 기대가 0이고 2차 도함수의 상한이 \(k(k-1)\)이기 때문이다. 양의 잡음에서 (2)는 정확한 두 성향 가정을 배제하며 \(R=5\)는 triple의 정밀도를 제한한다. 따라서 이는 외부 label을 추가하지 않고 균일 부류 가정의 민감도를 보는 고전적 대조다. 원시 입력 \(X\)를 허용한 별도 비교에서는 공급한 단위 진폭·직교성·알려진 또는 학습한 noise/offset을 명기하고 moments와 normalized BSC에 같은 정보를 준다. 그 결과는 v1의 방법 성과로 합치지 않는다. [Blischke (1960), 식 (2)–(5)](https://ecommons.cornell.edu/bitstreams/c028ff41-6c21-4167-96b9-616dd2e76383/download#page=2) · [Link (2003), 원저 초록](https://doi.org/10.1111/j.0006-341X.2003.00129.x)

확증 코드의 계약도 필요하다. 현재 phase2_density.py는 명시적으로 개발 A5 gates 1–4를 구현하고 고유 ensemble IDs를 요구한다. A5의 반복 cluster bootstrap, 중복 ID의 multiplicity, 대체 reference의 유효·보류 조건, 실제 배포와 all-world fallback은 본검증판이 사전 정의해야 할 항목이다. Bridge의 대체 reference 정책에는 membership 변경이 들어가므로 anchor 단독 효과를 추정한 결과로 읽지 않는다. 원고 Appendix와 계획의 동률 정렬에서 코드의 문자열 control ID와 사전 정의 순서가 같은지 설명해야 한다. 조건부 \(E_{\rm opt}\)와 \(E_{\rm joint}\)의 pairing에 대해 reference가 공유하는 데이터의 비대칭도 남긴다. [개발 코드 헤더·fit_shape·analyze_bank](../../../../src/phase2_density.py) · [계획 A5–A6와 BR4](../../../EXPERIMENT_PLAN.md#L102) · [분석기](../../../../scripts/analyze_phase2_bridge.py)

## 6. 선행연구가 제한하는 신규성과 원고 배치

| 원문에서 확인한 부분 | 원고에 필요한 해석 |
| --- | --- |
| Hinton–Zemel §§2–3의 Boltzmann recognition/free energy, Kappen–Gómez §2 식 (7)의 variance와 §4의 직교 회귀, Henniges et al. §2의 Gaussian BSC | 첫 자유에너지 autoencoder, 첫 Bernoulli sparse coding, 새 분산 항으로 주장할 수 없다. 입력 조건부 점 진폭 아래의 support surrogate와 세 가지 위험의 실험적 분리에 초점을 둔다. [Hinton–Zemel](https://www.cs.toronto.edu/~hinton/absps/cvq.pdf) · [원 VG](https://link.springer.com/article/10.1007/s10994-013-5427-7) · [BSC](https://static.notion-static.com/751c67948dfc49ea9372e0ad6c00d6bc/Binary_Sparse_Coding.pdf) |
| Soh v1 식 (18)–(19), 부록 A 식 (22)–(23), B 식 (24)–(25) | 템플릿·생성밀도 역문제의 직접 선행이다. 원래 두 branch의 가정과 \(\rho=0,q,1\)에서 0임을 명시한다. NNLS의 normalized weights만으로 사후분포가 정의되지 않는다. Native hard 조건부 반복법, (1)–(5), 별도 C2b 정책이 현재 기여 후보이다. [Soh et al.](https://arxiv.org/html/2509.06383v1) |
| Chanin–Garriga-Alonso §§3.1, 3.3, §3.6 식 (4), §3.7, §4 Fig. 9, App. G | 지정 toy에서 낮은 \(L_0\)에 MSE가 혼합을 선호할 수 있고 높은 \(L_0\)의 혼합은 별도 경험 결과다. \(c_{\rm dec}\)의 toy minimum과 LM probe elbow의 경험적 일치를 구별한다. VG의 방법 동기와 같은 bank 대조로 인용한다. [ICML 원문 기록](https://proceedings.mlr.press/v306/chanin26a.html) · [저자 v4 전문](https://arxiv.org/html/2508.16560v4) |
| Fallah–Rozell §3 식 (2)의 sampled shifted threshold, Velychko et al. Thm. 1과 §3의 Laplace/Gaussian 정지점 entropy, Lu et al. §4 Thm. 4.5의 VAEase | 아핀 점 진폭과 binary support가 이들 모델과 다른 점이다. VAEase의 결과는 정해진 manifold 모형과 작은 decoder variance의 전역해에서 active dimension을 설명한다. Baker–Li v3 §§4–5의 KL/sampling 대조는 여러 구현 차이와 TopK–Gaussian gate의 효과를 직접 분리한다. VG가 이를 포괄하거나 반박했다고 하지 않는다. [Fallah–Rozell](https://proceedings.mlr.press/v162/fallah22a/fallah22a.pdf) · [Velychko et al.](https://proceedings.mlr.press/v238/velychko24a/velychko24a.pdf) · [Lu et al., PMLR 전문](https://raw.githubusercontent.com/mlresearch/v267/main/assets/lu25w/lu25w.pdf#page=6) · [Baker–Li v3](https://arxiv.org/html/2509.22994v3) |
| Meinshausen–Bühlmann Def. 1 식 (5), Sun–Wang–Fang §3의 kappa criterion 및 Thm. 1 | 선택 재현성으로 tuning하는 일반 아이디어가 선행된다. Subsampling의 선택 일치 및 오류 제어에 쓰인 가정을 optimizer-given-data와 learned coordinates에 이식할 수 없다. [Stability selection](https://rss.onlinelibrary.wiley.com/doi/full/10.1111/j.1467-9868.2010.00740.x) · [Sun et al.](https://jmlr.org/papers/volume14/sun13b/sun13b.pdf#page=6) |
| Paulo–Belrose §§3–4, 6의 fixed-data seed alignment, Gerasimov et al. §§3.2, 6.3의 재현 가능한 하위공간, Nelson et al. Thms. 3.2, 3.6 | Hungarian, 초기화에 따른 instability, dictionary와 code consistency의 분리, aRIP 기반 근사 식별도 선행된다. VG의 차이는 고정 입력의 native hard mask를 density마다 반복해 생성 count를 추론하고 policy value까지 따로 검정하는 데 있다. [Paulo–Belrose](https://arxiv.org/html/2501.16615v2) · [Gerasimov et al.](https://arxiv.org/html/2606.12138) · [Nelson et al.](https://arxiv.org/pdf/2605.31245) |
| Jaynes §II, Tubiana–Monasson 식 (1)–(2)와 \(L\sim\ell/p\), Hou–Huang 식 (3), (5)–(6), Sakata–Kabashima의 thermodynamic dictionary-learning 분석 | 물리적 기여는 정확한 conditional ensemble·response와 근사 실패를 밝혀 주는 데 있다. RBM의 \(p\)는 weight connectivity이고 Hou–Huang의 \(q\)는 planted RF correlation이다. 유한 SAE의 firing fraction과 다르다. [Jaynes](https://bayes.wustl.edu/etj/articles/theory.1.pdf) · [Tubiana–Monasson](https://arxiv.org/html/1611.06759v2) · [Hou–Huang](https://arxiv.org/html/1911.02344v2) · [Sakata–Kabashima](https://arxiv.org/pdf/1203.6178) |
| Klindt et al. 공개 저자본 §§4–5.3 | 식별성, sparse inference/dictionary 학습, quantitative interpretation을 분리한다. 출판사 전문은 이번 조회에서 접근되지 않아 상세 가정은 author v1에서 확인했다. [공개 저자본](https://arxiv.org/html/2503.01824v1) · [출판사 DOI](https://doi.org/10.1038/s42256-026-01259-z) |

현재 [apssamp.bib](../../../../tex/aps/apssamp.bib)와 [SOURCE_LEDGER E001–E010](../../../../tex/aps/SOURCE_LEDGER.md)의 source/version 구분을 유지한다. §2에 Hinton–Zemel, BSC, stability tuning과 SAE seed 연구를 보태면 독창성의 최소 단위가 선명해진다. 이 검토에서 열린 수학·통계 원문까지 비교했을 때, **유한 native bank와 whole-fit law를 함께 조건으로 두고 두 branch의 오차를 자유-profile 위치와 정책 regret까지 잇는 조합**은 구체적인 기여 후보로 보인다. 요소별 계산은 선택 모멘트, U-statistic, 이차 차분, 분류위험의 적용이다. 선행연구 전반에 대한 우선권 판정은 유보한다. [9월 23일 연구 의도](../../../../idea-stage/runs/vg-sae-first-principles-20260923/IDEA_REPORT.md) · [9월 30일 PI 채택 근거](../../vg-sae-physics-literature-20260930/PI_SYNTHESIS.md)

**원고의 최소 개정.** Abstract와 Introduction에는 완료된 C1과 native coverage 결과, 그리고 C2의 검정 가능한 조건을 쓴다. §3에는 조건부 목적, precision과 hard readout의 경계를 두고 고정 noise와 learned precision의 반례를 짧은 박스로 연결한다. §4에는 (1), (5), 선택 정책 (6)을 제시한다. 부록에는 조건부 sampling의 증명, (2)–(4), 균형 subset 예, 정렬과 배포 충분조건을 둔다. §5의 주된 Phase 2 그림은 현재 0–3점과 range/holes의 차이를 보여 주는 것이 맞다. C2a와 C2b가 이후 실제로 평가되면 보고율·밀도오차와 all-world paired NMSE를 나란히 제시한다. 저널 선택과 관계없이 이 구성은 방법의 범위를 명확히 한다. PRE/PRX Intelligence 방향이면 조건부 반응과 근사 모형의 실패를, ML 방향이면 같은 정보 및 bank의 의사결정 이득을 앞에 둔다. 현 상태로는 강한 경험적 C2 주장에 필요한 적용성·확증 결과가 없다. 분포·과완비 폭이 다른 SynthSAEBench, 실제 LM, 의미 회복은 후속 외적 검증 범위다. 근거 표와 판정은 [PAPER_PLAN의 기여·배치](../../../../PAPER_PLAN.md#L33) 및 [APS 현행 실험과 한계](../../../../tex/aps/apssamp.tex#L793)에 대응한다.

검토 절차에는 project-local ARIS proof-checker의 가정·양화·극한 점검, paper-write의 주장과 절 배치, 두 physics 스킬의 단위·ensemble 점검, scientific critical thinking과 peer-review, deep-research의 원문 대조를 적용했다. 내부 연구 검토의 절차 출처는 Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel, Aubrey M. Brueckner (2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*이다. [arXiv 현행 기록](https://arxiv.org/abs/2609.00065)
