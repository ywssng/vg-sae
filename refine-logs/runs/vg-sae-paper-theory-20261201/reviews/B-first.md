# VG-SAE 논문 이론 검토 B

2026-12-01 · PI 내부 검토 · `vg-sae-paper-theory-20261201` 독립 1차

**판정은 수정 후 재검토다.** 현재 원고가 지지하는 결과는 VG-SAE의 조건부 선택 모형, 세 작은 교사에서의 추론·판독 대조, 두 개발 교사에서의 native hard 밀도 측정 한계다. 논문의 주 질문은 유지할 가치가 있다. 같은 데이터를 여러 번 학습해 얻은 hard mask 곡선에서 생성밀도를 추정하고, 그 밀도를 사용해 같은 VG bank에서 복원이 좋은 모델을 고를 수 있는가? 아래에서 두 질문에 필요한 조건을 별도로 증명한다. 특히 적합도와 생성밀도 오차가 연결되는 경우와, 전체 곡선에 거의 오차 없이 맞더라도 그 연결이 끊기는 경우가 모두 있다.

## 1. 원고가 입증한 범위

| 주장 | 근거와 원고에 쓸 수 있는 결론 |
|---|---|
| C1 · 선택 자유에너지와 추론 | §III 및 §V A–B의 135개 exact cell, 9개 frozen gate fit, 54개 joint fit은 세 teacher world에서 나온다. Orthogonal control은 인수분해와 affine gate의 표현 가능성을 확인한다. 조작한 겹침 쌍에서는 covariance와 reverse-KL gap이 관측됐다. Frozen refinement가 자유에너지를 낮추고 큰 겹침에서 marginal Brier, NLL, MSE를 악화시킨 사례를 남긴다. Best-found MF는 전역 해의 인증이 아니므로 encoder와의 차이에는 현재 탐색 예산이 반영된다. $\gamma=2$에서 variance ablation의 mean MSE는 $.01805\to.000179$, full stochastic MSE는 $.03222\to4.00493$였다. 이 비교는 batch-profiled precision의 반응을 포함한다. [원고 §V A–B](../../../../tex/aps/apssamp.tex#L554) · [9월 24일 원본 결과](../../vg-sae-first-principles-20260924/EXPERIMENT_RESULTS.md) |
| C2a · 생성밀도 | A0의 이상적·이질적·복제된 mask는 관측량과 solver의 대조다. 이질적·복제된 mask에서도 모양을 통과한 결과를 본문에 유지한다. W1의 350 fits, 1,050 snapshots, 96개 완결 분석은 두 개발 world다. 공통 타깃은 전부 0–3개였고, 주 분석은 4k와 8k 모두 각 world에서 한 점이었다. 직교 world에서는 저밀도 범위를 못 열었고, random world에서는 넓은 범위 안에 run마다 다른 빈 구간이 생겼다. 적합 전 보류였으므로 template residual의 결과는 없다. [원고 §V C–D와 부록 C](../../../../tex/aps/apssamp.tex#L709) · [W1 최종 결과](../../vg-sae-cloud-20260930/BRIDGE_RESULT.md) |
| C2b · 운영점 선택 | BR5는 `measurement_unresolved`, W2는 gated, C2a/C2b는 unentered다. 선언한 선택기는 추정 성공과 배포 가능을 별도로 기록하고 어느 하나를 충족하지 못하면 world 전체에서 hard-MSE 선택기로 돌아간다. 36개 새 world의 독립 test 결과가 있어야 all-world paired 효과와 same-bank regret을 주장할 수 있다. [실험 계획 A6, BR5, P2-B](../../../EXPERIMENT_PLAN.md#L131) · [실행 추적표](../../../EXPERIMENT_TRACKER.md) |

9월의 시작점은 L1 shrinkage와 wrong $L_0$ 문제에 대응해 **VG-SAE 자체를 개발하는 것**이었다. 9월 21일의 오래된 checkpoint 선택에서 exponential 계수·F1 신호와 입력 fidelity 비용이 공존했다. 9월 22일의 3-world pilot은 일부 matched 사례를 지지했지만 L1·Jump의 coverage와 강한 대조가 부족했다. Learned scalar prior와 moment $\beta$ 초기화는 현재 예산에서 보편적 이득을 주지 않았고, 순차 보정이나 covariance 개입의 부분적 개선은 비용·진폭·부호·밀도와 분리해야 한다. 이 결과를 본 비교 이전의 방법 개발 근거로 유지한다. 기존 Stage 1/2·SynthSAEBench 표는 calibration 독립성, hard/soft 축, 폭·모형별 선택 기회를 대조한 뒤에만 인용한다. $K_{\rm teacher}\ne K_{\rm SAE}$이면 같은 expected count를 특징 복원의 유일한 목표로 둘 근거가 없고, LM CE/KL·probe·개입은 각각 다른 외적 검증이다. [원래 연구 목표와 통합 근거](../../../../.agents/project-memory.md) · [연구 계약](../../../../idea-stage/docs/research_contract.md) · [9월 22일 설계](../../../../idea-stage/runs/vg-sae-sparse-but-wrong-20260922/README.md) · [재현 기록](../../../../REPRODUCTION_NOTES.md)

## 2. C1 · 어떤 자유에너지와 응답을 유도했나

$x$가 주어졌을 때 $u_j=a_j(x)d_j$, $N=\sum_j s_j$, $y=x-b$라 하자. 관측 단위의 역제곱인 $\beta$와 무차원 필드 $\gamma$로 $\mathcal E_x(s)=\beta\|y-\sum_j s_ju_j\|^2/2+\gamma N$을 쓴다. $\mathbb E_Q\mathcal E_x-H(Q)+\log Z_x=\mathrm{KL}(Q\|p_c)$는 $p_c=e^{-\mathcal E_x}/Z_x$를 대입하면 얻는다. 곱 Bernoulli $Q$에서는 제곱오차의 기대값이 평균 코드의 제곱오차와 $\sum_j m_j(1-m_j)\|u_j\|^2$의 합이다. 각 진폭이 관측 전에 외생적으로 주어지고 등방 Gaussian 잡음을 쓰는 모형에서는 $\eta=1$인 목적함수가 Gaussian ELBO와 일치한다. $a$를 $x$로 만드는 네이티브 모형에서는 지지집합 $s$에 대한 조건부 변분 원리가 성립한다. 예를 들어 $d=K=1,\ D=1,\ b=0,\ a(x)=\operatorname{softplus}(x)$에서 $s=1$의 Gaussian 커널은 $x\to+\infty$일 때 양의 상수로 수렴해 적분이 발산한다. $s$에 대한 정규화로는 이 입력 커널의 정규화가 따라오지 않는다. [원고 §III](../../../../tex/aps/apssamp.tex#L203) · [네이티브 구현](../../../../src/sae_model.py#L182) · [Kappen–Gómez, §2 식 (3)–(9)](https://arxiv.org/pdf/1109.0486)

$\eta=1$일 때 선택 비용은 $\gamma\sum m_j+K\log(1+e^{-\gamma})-\sum H(m_j)$다. Soh 등의 v1에서 prior인 식 (6)이 부호를 정하며 식 (9), (13)의 선형항과 충돌한다. 정규화 상수는 고정 $\gamma$에서 gate를 최적화할 때 제거할 수 있지만 $\gamma$를 비교하거나 학습하는 목적값에는 필요하다. 자유롭게 맞춘 $\gamma$의 내부 정상조건은 $\operatorname{sigmoid}(-\gamma)=\mathbb E[\sum_j m_j/K]$다. 이는 내생적 soft occupancy와의 일치다. $\beta\to0$에서 고정 $\gamma$의 조건부 계는 그 Bernoulli prior에 접근한다. 균일 분포는 $\gamma=0$에서 얻는다. $\beta\sigma^2=1$은 실제 잡음 척도가 주어질 때에만 뜻이 정해진다. [Soh 등 v1, §II.2 식 (6), (9)–(13)](https://arxiv.org/html/2509.06383v1#S2.SS2) · [구현의 prior와 Gaussian 항](../../../../src/sae_model.py#L257)

**고정 계와 정밀도 프로파일의 응답.** 로그 분배함수를 미분하면 $-\partial_\gamma\langle N\rangle=\operatorname{Var}(N)$이다. $J_{ij}=\beta u_i^\top u_j$는 에너지의 쌍항이다. 두 비트의 다른 비트들을 고정하면 조건부 교차비는 $e^{-J_{ij}}$지만, 다른 비트를 적분한 일반 사전에서 쌍 covariance의 부호까지 이 식으로 정할 수 없다. 안정된 내부 MF 가지에서는 $\mathcal H_{jj}=1/[m_j(1-m_j)],\ \mathcal H_{ij}=J_{ij}$이고 implicit differentiation이 $\mathbf1^\top\mathcal H^{-1}\mathbf1$을 준다. 이 응답, $\sum m_j(1-m_j)$, exact count variance, hard firing, 재학습의 기울기는 각각 다른 관측량이다. 유한 $K$에서 $Z_x$는 양의 유한 지수합이므로 실수 필드에서 해석적이다. 회전 대조는 $x,b,D$와 두 인코더 입력 가중치를 함께 보존 변환하는 조건부 계에 적용된다. Adam 재학습이나 replica 상전이의 근거는 별도로 필요하다. [원고 §III Interaction and response](../../../../tex/aps/apssamp.tex#L390) · [Tubiana–Monasson, 식 (1)–(2)와 Fig. 3](https://arxiv.org/html/1611.06759v2) · [Hou–Huang, 식 (1), (5)–(6)](https://arxiv.org/html/1911.02344v2)

추가로 같은 고정 batch를 두고 profile floor가 비활성인 영역에서 응답 차이를 계산할 수 있다. 평균 에너지 $\bar E>0$, 선택 비용 $\bar R$에서 $\beta_* =d/(2\bar E)$다. gate 좌표 $m$에 대해 $u=\nabla_m\bar E$라 두면

$$
\mathcal H_{\mathrm{profile}}
 = \underbrace{\beta_*\nabla^2\bar E+\nabla^2\bar R}_{\mathcal H_{\mathrm{fixed}}\text{ at }\beta_*}
   -\frac{\beta_*}{\bar E}uu^\top.
$$

$\nabla(d\log\bar E/2)=\beta_*u$를 한 번 더 미분하면 된다. 같은 내부 정상점에서 $\mathcal H_{\mathrm{profile}}\succ0$이면 $\mathcal H_{\mathrm{fixed}}\succ0$이다. $h=\nabla_m(\mathrm{mean}_x\sum_j m_j)$로 정규화한 field response는 두 Hessian에서 $h^\top\mathcal H^{-1}h$이고, 역행렬의 순서에 의해 profile 쪽이 크거나 같다. $u^\top\mathcal H_{\mathrm{fixed}}^{-1}h\ne0$이면 rank-one 역행렬 공식에서 부등호가 엄격하다. 따라서 같은 stationary point라도 profile을 다시 풀면 응답이 달라질 수 있다. 실제 minibatch SGD의 곡선은 이 고정 batch 미분과 별개다. 바닥값 위에서도 $E_{\mathcal B}\log\bar E_{\mathcal B}\le\log E_{\mathcal B}\bar E_{\mathcal B}$이므로 shared $\beta$의 모집단 profile과 batch objective를 구분한다. 구현은 $2\bar E/d$를 clamp해 바닥 아래 risk의 gradient를 0으로 만든다. $\beta$ 상한을 둔 Gaussian 최적화였다면 바닥 아래에도 선형 cost가 남는다. [원고 식 (profiled-beta)와 (profiled-beta-loss)](../../../../tex/aps/apssamp.tex#L318) · [바닥과 learned 분기](../../../../src/sae_model.py#L272)

**복원에 필요한 통제.** 유한 $\gamma$에서 $D=I_d,\ b=-t\mathbf1,\ m=\operatorname{sigmoid}(t),\ a=\operatorname{softplus}(X+t\mathbf1)$인 finite-weight 경로를 택하면 관측된 $X$에 대한 full stochastic 제곱오차 $R_t$의 각 좌표 항은 $(1-m)E(X_j+t)^2+mE\,\operatorname{softplus}(-X_j-t)^2$다. 유계 신호와 Gaussian 잡음에서는 첫 항이 $O((1+t^2)e^{-t})$이고, $\operatorname{softplus}(z)\le e^z$로 둘째가 $O(e^{-2t})$다. 선택 KL은 유계이며 $\beta_t=d/R_t$를 넣으면 Gaussian cost는 $d[1+\log(2\pi R_t/d)]/2\to-\infty$다. Bias를 허용하는 $K\ge d$에도 같은 경로가 있다. 첫 $d$개 열에 위 구성을 쓰고, 나머지는 임의 단위 열에 $m=\operatorname{sigmoid}(-t)$와 상수 진폭 1을 준다. 추가 합벡터의 제곱기댓값은 $(K-d)^2\operatorname{sigmoid}(-t)$ 이하이고, 전체 risk는 각 부분 제곱오차 합의 두 배 이하이다. 따라서 $R_t\to0$과 learned loss의 발산이 두 폭에서 성립한다. 고정 $\beta$의 유한 하한과 바닥을 쓰는 배치 목적함수에는 각각 별도의 분석이 적용된다. $\beta\sigma^2=1$인 10월의 두 finite-amplitude 비교에서는 같은 $D,H$에서도 관측 목적값이 내려가고 hard coefficient NMSE가 올랐다. 그 계약은 두 모델의 순서를 증명한다. 작은 clean risk를 가진 클래스 **전체**와의 분리는 다른 10월의 overprecision 사례에서만 인증되었고, matched $\beta=400$의 분리는 미해결이다. [정밀도 및 amplitude 결과와 freeze](../../vg-sae-colab-continuation-20261013/CONTINUATION_REPORT_KO.md) · [matched source freeze](../../vg-sae-colab-continuation-20261013/MATCHED_SOURCE_FREEZE_v1.json) · [12개 고정 finite-noise 계약](../../vg-sae-colab-continuation-20261003/NATIVE_NOISE_OBSTRUCTION_PROTOCOL.md)

정규화된 prior의 대칭도 별도로 적는다. 상수 진폭 1과 $\gamma=0$에서 $D'=-D,\ b'=b+D\mathbf1,\ m'=1-m$를 함께 쓰면 $s'=1-s$와 짝지은 모든 재구성과 KL이 같다. Hard support는 tie를 빼고 보완된다. 그래서 frozen sign-only 개입의 음성 결과만으로 공동 파라미터의 방향을 정할 수 없다. [원래 평균위험 유도의 §5](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-cloud-20260930/AVERAGE_RISK_MARGIN_BRIDGE_20261001.md)

Clean stochastic risk $C$와 fixed-$\beta$ 관측 목적값을 연결할 때는 Stein 보정이 필요하다. $Y=b_*+D_*S,\ X=Y+\sigma Z,\ f(X)=b+D(m\odot a)$에서 $C=R_{\rm obs}-d\sigma^2+2\sigma^2 E\operatorname{div}f$다. $Y$에 조건을 걸고 Gaussian 부분적분을 적용하면 두 위험에 공통인 Bernoulli 분산항은 소거된다. 유한 sigmoid/softplus 가중치의 매끈한 $f$ 및 Gaussian 혼합 입력은 필요한 적분 가능성을 만족한다. Hard threshold에는 경계항이 필요할 수 있다. Clean risk와 gate KL로 기하를 증명한 기존 local-flip/anchor 정리는 소스에 명시된 square invertibility, unit columns, nonnegative amplitude, 구조적 패턴 확률 및 엄격한 오차 여유를 요구한다. 8,192행 범용 SURE envelope와 ambient triple-tensor 반경의 예산 장애는 각각 그 인증식의 한계다. 이 두 도구를 현재 bank의 복원 인증으로 쓰기에는 필요한 조건과 분해능이 부족하다. [원래 평균위험·margin 유도](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-cloud-20260930/AVERAGE_RISK_MARGIN_BRIDGE_20261001.md) · [local-flip, §§1–4](../../vg-sae-cross-model-continuation-20261013/ASTRA_INITIAL_REVIEW.md) · [finite-bank 예산 정리](../../vg-sae-cross-model-continuation-20261013/FINITE_SAMPLE_BUDGET_OBSTRUCTION.md) · [20:43 감사의 증명 4](../../vg-sae-theory-audit-20261201/IDENTIFICATION_PROOFS_KO.md)

정규화된 단위 진폭의 직교 BSC는 양성 대조다. 곱 사후가 정확해 전역 모집단 ELBO는 $D,p,\sigma^2,b$를 양의 열 순열까지 회복한다. 유한 G1은 $D,p,\sigma^2$를 학습했고 구조로 직교·단위 진폭·희소 방향을 주었다. 이관 요약의 “known dictionary”와 달리 세부 결과에서는 사전 방향을 주지 않았다. Likelihood로 고른 네 group에 성공이 있고 32 starts 중 8개의 잘못된 정상점도 남는다. G2는 물려받은 마스크의 짧은 retention이며 잘못된 마스크를 고치지 못했다. 별도의 known-$D$ 두 원자 대조는 $0<p_0<1/2$, $d\ge2$, 단위 진폭, 공통 추정분산, $I\Subset(0,1/2)$가 $[p_0(1-p_0),p_0]$를 포함할 때 $\sigma\downarrow0$와 $\|d_1+d_2\|/\sigma\to\lambda$를 함께 보낸다. 모든 고정 $0<\lambda<\infty$의 limiting global MF optimum은 그 구간 내부다. $\lambda=0$ anchor와 고정 양의 $\lambda$의 prelimit exclusion을 구분한다. 20-cell terminal 검증은 남은 연결성분별 폭을 확인했고 실제 $\sigma=.05$에서 같은 strict bracket의 충분조건은 미인증이다. 이 물리 대조는 count-changing ambiguity의 예로 부록에 둔다. [G1 결과](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-generative-20261002/RESULT.md) · [G2 결과](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-native-retention-20261002/RESULT.md) · [두 원자 원증명](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-generative-reassessment-20261002/joint_global_sign_proof_20261002/PROOF_PACKAGE.md) · [유한 잡음과 검증 상태](../../vg-sae-colab-continuation-20261003/CONTINUATION_REPORT_KO.md) · [population source freeze](../../vg-sae-colab-continuation-20261003/POPULATION_SOURCE_FREEZE_v1.json)

## 3. C2a · 두 방향 오류를 허용하는 native 곡선

**대상.** 교사, 훈련 자료, align 패널, 별도 reference bank와 선택 규칙을 고정한 조건 $W$를 둔다. 반복 하나는 초기화·배치 순서와 모든 field checkpoint를 포함하는 bank 하나다. $t$는 native density를 맞추려는 명목 타깃이고 실제 가로축은 $\rho_t$다. 공통 대응에서 새 행 $(X,S)$와 균일 슬롯 $J$를 뽑고, $T=S_J$, $q=\Pr(T=1)=L_0^\star/K$로 둔다. 아래 $\pi_t(X,J)=\Pr_{\rm fit}(H_{t,J}(X)=1\mid W)$에는 해당 coverage 조건도 포함할 수 있다. 평균은 행과 슬롯에 대해 취한다. 생성 bit $T$는 같은 $X$에서 여전히 무작위일 수 있다. 참 슬롯의 사후 대응은 오류 진단에만 쓴다. [원고 §IV A–B](../../../../tex/aps/apssamp.tex#L441) · [실험 계획 A1–A5](../../../EXPERIMENT_PLAN.md#L62)

**정확한 오차식.** $g(u)=u(1-u),\ \rho=E\pi,\ U=Eg(\pi)$로 두고 $e_+=E[(1-T)\pi],\ e_-=E[T(1-\pi)]$를 오탐·미탐 **질량**으로 정의한다. $\rho=q+e_+-e_-$다. $V=q\operatorname{Var}(\pi\mid T=1)+(1-q)\operatorname{Var}(\pi\mid T=0)$는 group 내 성향 이질성이다. $0<q<1$에서 다음 식이 성립한다.

$$
U-f(\rho;q)=
\begin{cases}
 2\rho e_+/q-e_+^2/[q(1-q)]-V,&\rho\le q,\\[2pt]
 2(1-\rho)e_-/(1-q)-e_-^2/[q(1-q)]-V,&\rho\ge q .
\end{cases}
\tag{1}
$$

아래쪽 가지에서는 $E[\pi\mid T=1]=(\rho-e_+)/q$, $E[\pi\mid T=0]=e_+/(1-q)$이므로
$E\pi^2=(\rho-e_+)^2/q+e_+^2/(1-q)+V$다. $U=\rho-E\pi^2$에서 아래쪽 식을 얻는다. 위쪽 식은 $(1-T,1-\pi,1-\rho,1-q)$에 같은 계산을 적용한다. $\rho=q$에서는 $e_+=e_-$라 두 가지가 일치한다. $g$가 $[0,1]$에서 1-Lipschitz이므로 각 가지에서 이상적인 두 group 평균과 비교하면 $|U-f|\le 2e_{\rm cross}+V$이며, $e_{\rm cross}$는 아래에서 $e_+$, 위에서 $e_-$다. 의도적으로 과소·과다 선택하는 구간에서는 반대편 오류까지 작다는 가정이 불필요하다. 교차 오류의 항과 이질성의 항이 상쇄될 수 있으므로 작은 잔차로 두 항을 따로 상한할 수 없다. 또 $U\le\rho(1-\rho)$는 모든 propensity의 Jensen 상한이다. 독립 random mask에서 나타나는 이 상한은 생성밀도와 무관하다. [Soh 등 v1, §III.1.4 식 (17)–(19), 부록 A 식 (20)–(23)](https://arxiv.org/html/2509.06383v1#A1)

각 $t$에서 reference와 truth 사이의 공통 열 순열을 하나 고정하고, 그 위에서 실제 Hungarian mask와 evaluator 대응 mask를 $H,H^o$라 하자. $d_t=E\|H-H^o\|_1/K$라면 열 순열은 $\rho$를 정확히 보존하고 $|U-U^o|\le E|\pi-\pi^o|\le d_t$다. 기대값의 삼각부등식과 $g$의 Lipschitz 성질이면 충분하다. 따라서 (1)의 양에 $d_t$를 더하면 실제 관측량의 수직 오차 한계를 얻는다. 이 조건은 signed cosine 자체로 인증할 수 없다. 중복된 원자는 좋은 cosine과 불확실한 대응을 동시에 낼 수 있다. 개발에서는 같은 frozen bank에서 $e_\pm,V,d_t$를 사후 평가하고, $E\pi^2$는 서로 다른 seed 두 개의 $H_rH_s$로 추정할 수 있다. 분산 추정의 group 평균 제곱과 profile bias에는 별도의 오차가 남는다. 확인 단계에서는 selector 출력을 먼저 잠그고 truth는 평가에만 쓴다. [구현 `signed_assignment`와 `analyze_bank`](../../../../src/phase2_density.py#L33) · [A0 대조](../../../../tex/aps/apssamp.tex#L709)

**가능성과 한계가 같은 구성에서 나타난다.** 직교 단위 진폭 교사에서 $F_j(X)=\mathbf1[d_{*j}^\top(X-b_*)>1/2]$인 native affine hard gate를 생각하자. 진폭 1은 상수 softplus로 표현된다. 아래쪽에서는 $K$개 중 정확히 $\ell$개의 슬롯에 무작위로 $F$를 적용하고 나머지는 끈다. 위쪽에서는 정확히 $\ell$개를 강제로 켜고 나머지에 $F$를 적용한다. 상수 off/on은 유한 gate bias로 구현된다. Bank마다 순열 하나를 뽑아 각 control에서 그 순열의 앞 $\ell$개를 쓸 수 있다. $c=\ell/K$에서 propensity는 아래쪽 $cF$, 위쪽 $F+c(1-F)$다. 교사 좌표가 동일 분포이므로 각 반복의 모집단 $\rho$도 그 가지 안에서 정확히 같다. $r=EF$이면 평균과 불확실성은 각각 $(cr,rc(1-c))$ 및 $(r+c(1-r),(1-r)c(1-c))$다. 그러므로 **두 가지 모두 정확히 $f(\rho;r)$**를 따른다. $e=\Phi(-1/(2\sigma))$에서 $r=q+(1-2q)e$다. $|r-q|\le e$이고 $f$는 $q$에 대해 1-Lipschitz이다. 양의 잡음·이질적 propensity·동시 오탐과 미탐을 허용하고도 $q$에 가까운 곡선을 만드는 유한 네이티브 대조다. 여기서 원자와 오프셋은 공급했고 seed law를 직접 구성했다. 실제 Adam의 반복 분포와 11개 타깃의 coverage는 따로 검증해야 한다. 같은 구성에서 다른 $F$를 넣으면, 높은 적합도는 **그 판독기의 밀도 $r$**를 설명한다. 이전 감사의 좌표 순위 게이트는 바로 이 경로로 서로 다른 생성밀도에서 전체 mask 법칙이 같아지는 예를 준다. [20:43 감사의 증명 1–2](../../vg-sae-theory-audit-20261201/IDENTIFICATION_PROOFS_KO.md)

양의 Gaussian 잡음에서 $T=0,1$인 입력분포는 서로 절대연속이다. 모든 $x$에서 두 혼합밀도가 양수여서, 눈가림 판독기의 선택 확률을 한 집단에 적분해 0을 얻으면 다른 쪽에 적분해도 0이다. 미탐 0의 경우는 비선택 확률에 같은 논리를 적용한다. 다른 bit를 모두 공개하는 더 쉬운 두 정규분포 검정에서도 TPR은 $\Phi(\Phi^{-1}(\mathrm{FPR})+\|d_{*j}\|/\sigma)$ 이하이다. 이 제약은 정확한 한쪽 무오류 가지에 적용된다. 유한 패널에서 우연히 0인 경우나, (1)의 오차가 상쇄된 곡선은 허용된다. [Dong–Roth–Su, §2의 Gaussian 검정력 함수](https://arxiv.org/pdf/1905.02383#page=10)

**coverage만으로 해결할 수 없는 정확한 경우도 있다.** 고정 직교 $D$, 단위 진폭, $\beta>0$에서 각 $\gamma$의 exact gate는 아핀 로짓 $\beta[d_j^\top(X-b)-1/2]-\gamma$로 구현된다. 모든 반복이 같은 hard gate를 반환하면 $U_{\rm hard}=0$이다. 반면 양의 Gaussian 혼합밀도 아래 $\gamma$를 움직이면 모집단 $\rho$는 1에서 0으로 연속적으로 감소한다. 모든 내부 밀도에 접근할 수 있는 통제된 네이티브 곡선도 flatness 때문에 보류할 수 있다. Soft-total의 within 항은 남는다. 따라서 정확한 조건부 추론의 성공은 repeated hard estimator가 요구하는 변동을 보장하지 않는다. 원고 A0의 단일 밀도 stable-correct 사례와 별도로 §IV에 넣을 수 있는 대조다. [원고의 orthogonal logit과 A0](../../../../tex/aps/apssamp.tex#L400)

## 4. 유한 반복과 유한 행에서 남는 오차

**추정 단위는 전체 fit과 입력 행이다.** `src/sae_sweep_eval.py`의 `paper_style_sigma_sel`은 입력 축을 평균한다. 현재 `src/phase2_density.py`는 전체 fit을 첫 축으로 쓰며 개발용 shape gate 1–4를 구현한다. 확인용 bootstrap·배포·복원 결과를 이 함수의 shape 판정으로 대체할 수 없다. [기존 input-axis 지표](../../../../src/sae_sweep_eval.py#L343) · [개발 estimator](../../../../src/phase2_density.py#L1)

$W$ 아래 $R\ge2$개의 bank가 iid이고, select의 $n$개 새 행이 bank 및 align 패널과 독립이라고 가정한다. RNG를 여러 control에서 공유해도 한 bank에 포함시킨다. 타깃의 대응은 고정 reference와 각 bank에서 정해지며, 반복 간에 합의한 consensus reference를 이용하면 아래 독립성 조건을 다시 확인해야 한다. 평균 mask $\bar H$에 쓰는 $R/(R-1)$ 보정은 다음 공식과 같다.

$$
\widehat U_t=\frac1{n\binom R2}\sum_{i=1}^n\sum_{r<s}
       \frac{\|H_{r,t}(X_i)-H_{s,t}(X_i)\|_1}{2K},
\qquad
\widehat\rho_t=\frac1{nR}\sum_{i,r}\frac{\|H_{r,t}(X_i)\|_1}{K}.
\tag{2}
$$

한 셀에 1이 $k$개면 불일치가 $k(R-k)$개다. 한 입력·슬롯을 고정하면 독립 두 fit의 불일치 확률은 $2\pi(1-\pi)$다. 따라서 두 통계량은 정의한 ensemble의 $U_t,\rho_t$에 불편이다. 교환가능하지만 상관된 반복에서는 조건부 pair covariance가 $\widehat U_t$의 기댓값에서 빠지므로 보정의 의미가 달라진다. 같은 행의 여러 슬롯이나 같은 run의 여러 field를 독립으로 세면 안 된다. 전부 같은 데이터를 쓰는 $E_{\rm opt}$에는 고정한 training dataset이 $W$에 들어간다. $E_{\rm joint}$에서는 dataset과 optimizer를 함께 한 반복으로 묶는다. 공유 reference는 두 조건부 ensemble 사이의 차이에도 영향을 줄 수 있다. 대체 reference와 membership을 함께 바꾸는 BR4는 그 합성 변화에 대한 민감도다. [구현 `uncertainty_observables`](../../../../src/phase2_density.py#L69) · [BR1–BR4](../../../EXPERIMENT_PLAN.md#L151)

한 bank를 바꾸면 두 통계의 변화는 각각 최대 $1/R$이다. $\widehat U_t$에서는 $R-1$쌍만 바뀌고 쌍 kernel의 범위 길이는 $1/2$다. 한 행의 교체는 $\widehat U_t$에 $1/(2n)$, $\widehat\rho_t$에 $1/n$을 준다. 독립 변수들을 순서대로 공개하는 Doob martingale에서 각 차분의 조건부 범위 길이는 이 교체 한계 이하다. Hoeffding의 지수 모멘트 부등식을 순차 적용하면 $\Pr(|Z-EZ|>\epsilon)\le 2\exp[-2\epsilon^2/\sum c_i^2]$이다. 따라서 사전 지정한 $M$개 타깃에서 union bound를 쓰면 동시 오차 한계는

$$
\eta_\rho=\sqrt{\tfrac12(1/R+1/n)\log(4M/\alpha)},\qquad
\eta_U=\sqrt{\tfrac12(1/R+1/(4n))\log(4M/\alpha)}.
\tag{3}
$$

가정 아래 모든 타깃의 두 오차가 각각 이 한계 이내일 확률은 적어도 $1-\alpha$다. 서로 다른 타깃 사이의 독립성은 필요 없다. 이 분포 자유 한계는 현재의 작은 $R$에서 좁은 구간을 약속하지 않는다. 예를 들어 동일한 $D=I$에서 전체 bank가 항상 첫 절반 또는 나머지 절반의 슬롯을 켜는 두 유형 중 하나를 seed당 뽑으면 모든 fit의 $\rho=1/2$다. 첫 유형의 확률을 $\lambda$라 할 때 $U=\lambda(1-\lambda)$이고, 행을 무한히 늘려도 관측은 $R$개의 유형 추첨으로 환원된다. Repeat-cluster bootstrap은 민감도 진단 역할을 한다. [Hoeffding (1963), §2 Theorem 2 식 (2.6), §4의 증명](https://userpages.cs.umbc.edu/lomonaco/f08/643/hwk643/Hoeffding.pdf#page=4) · [McDiarmid (1989), bounded differences](https://doi.org/10.1017/CBO9781107359949.008) · [Liu–Roeder–Wasserman, §3.2와 Theorem 1](https://proceedings.neurips.cc/paper/2010/file/301ad0e3bd5cb1627a2044908a42fdc2-Paper.pdf#page=4)

**coverage가 조건부 모집단을 바꾼다.** Reference와 align 패널을 고정하고, $C_{rt}$를 반복 $r$이 align 기준으로 타깃 $t$를 커버하는 사건이라 하자. $p_t=\Pr(C_{rt}\mid W)$라면 reference가 커버한다는 조건 아래 모든 반복의 coverage 확률은 $p_t^R$이다. 이 교집합에 조건을 걸면 bank들은 각자 $C_{rt}$로 잘린 동일 분포에서 여전히 독립이다. (2)–(3)은 이 **covered-fit** 모집단에 대해 성립한다. 전체 bank 분포의 propensity와 조건부 propensity의 차이는 $\pi=p_t\pi_C+(1-p_t)\pi_{\neg C}$로부터 점별 최대 $1-p_t$이고, $\rho$와 $U$에도 같은 절대 차이 상한이 적용된다. 이 차이는 반복을 늘려도 줄어들지 않는다. 식 (3)의 동시 사건은 각 타깃에서 align coverage와 오차 위반이 함께 일어날 확률을 먼저 상한하고 union을 취하면 된다. 이후 select drift 검사와 중복 제거로 남은 부분집합에 사건을 적용한다. 최종 retained set이나 보고 성공 전체에 먼저 조건을 걸면 이 독립성 논증은 적용되지 않는다. [구현의 align→select 순서](../../../../src/phase2_density.py#L180)

한정된 타깃 목록에서 $p_t=1$인 reference-eligible 타깃이 7개 미만이면, $R$을 늘릴수록 7점 gate를 통과할 확률은 0에 접근한다. 통과하려면 적어도 하나의 $p_t<1$ 타깃이 살아야 하고 그 확률의 합은 $\sum_{t:p_t<1}p_t^R$ 이하이다. 고정한 7점 집합을 모두 커버할 확률이 $1-\alpha$ 이상이려면 한 bank에서 그 집합의 동시 coverage 확률이 적어도 $(1-\alpha)^{1/R}$이어야 한다. 현재 W1에서는 범위 부족과 중간 density hole을 각각 기록해야 한다. 단순히 seed 수를 늘리거나, 기존 bracket 내부에서 midpoint를 몇 차례 더 추가한다는 이유로 이 조건을 해소했다고 볼 수 없다. 새 protocol에서는 고정된 field 지원 범위, 빈 구간에서의 분해능, reference 포함 common coverage를 개발 단계에 명시한다. 지지구간을 바꿔도 실제 native checkpoint와 $m>1/2$는 그대로 estimand의 일부다. [BR5 잠금 조건](../../../EXPERIMENT_PLAN.md#L187) · [W1 두 종류의 coverage 실패](../../vg-sae-cloud-20260930/BRIDGE_RESULT.md)

유한 패널 자체를 대상으로 하면 $(X_i,S_i)$를 고정하고 seed 변동만 취한다. 이때 식 (1)의 $q$는 $q_n=n^{-1}\sum_i\|S_i\|_0/K$이며, C2a의 답은 여전히 $q^\star$다. 독립 행의 $[0,1]$ count 평균에 Hoeffding을 적용하면 $|q_n-q^\star|\le\sqrt{\log(2/\alpha_q)/(2n)}$이다. 독립 Bernoulli teacher bits라는 추가 가정에서는 이 truth 평균에만 $nK$를 쓸 수 있다. 따라서 패널 중심의 정리를 쓰면 마지막에 $|q_n-q^\star|$를 더한다. 처음부터 모집단 $q^\star,\rho_t,U_t$에 식 (1)과 (3)을 적용했으면 행 오차는 그 안에 포함된다. [P2-B의 모집단 target](../../../EXPERIMENT_PLAN.md#L197)

## 5. 자유 scale·baseline을 둔 profile 분리 정리

남은 실제 밀도 $x_1<\cdots<x_k$가 현재 7점 gate를 통과하고 $q_0\in(0,1)$이 참 목표라고 하자. $q_0$ 양쪽에 세 점씩 있고, 가장 가까운 grid 후보 $q_g$도 admissible하다고 가정한다. 오차가 있는 가운데 이 조건을 얻으려면, 예를 들어 모집단 밀도와 $q_0$ 사이의 세 번째 점의 여유가 $\eta_\rho+|q_g-q_0|$보다 커야 한다. $A_0>0$, $b_0\ge0$가 모든 점에서 공통이고 $\|y-A_0 f(x;q_0)-b_0\mathbf1\|_2\le E$라 하자. 자연 정규화 $A_0=1,b_0=0$에서는 (1)–(3)과 대응 오차를 합쳐 다음 $E$를 잔차의 상한으로 쓸 수 있다.

$
 E=\left[\sum_{t\ {\rm retained}}(\eta_U+\eta_\rho+2e_{{\rm cross},t}+V_t+d_t)^2\right]^{1/2}.
$
 일반 $A_0,b_0$에서는 $|U_t-A_0f(\rho_t;q_0)-b_0|$에 별도 상한 $\epsilon_t$가 필요하며, 항은 $\eta_U+A_0\eta_\rho+\epsilon_t$가 된다. $A,b$를 적합할 자유만으로 그런 상한은 생기지 않는다. $f$의 각 가지를 미분하면 $x$와 $q$ 양쪽에서 각각 기울기 절댓값이 최대 1이고 접합점에서 연속이다.

**명제.** $(\hat q,\hat A,\hat b)$를 현 profile의 최소 잔차 후보라고 하자. 첫 세 점을 $x_i$로 쓰고 각 $i$에서 다른 두 인덱스가 $j,\ell$일 때
$w_i(q)=(q-x_j-x_\ell)/[(x_i-x_j)(x_i-x_\ell)]$라 둔다. 그러면

$$
 |\hat q-q_0|
 \ \le\
 \frac{q_0\|w(\hat q)\|_2}{A_0}
 \big[2E + A_0\sqrt{k}\,|q_g-q_0|\big].
\tag{4}
$$

**증명.** 모든 admissible 후보와 $q_0$에 대해 첫 세 점은 $q$보다 작다. 그 세 점에서 각 곡선은 $b+Ax-Ax^2/q$다. 두 곡선의 차이를 다항식 $d_0+d_1x+d_2x^2$로 쓰면 $d_1+\hat q d_2=A_0(1-\hat q/q_0)$이다. Lagrange 보간에서 같은 선형함수는 세 점의 곡선 차이와 $w(\hat q)$의 내적이고, Cauchy–Schwarz로 상한한다. 전체 곡선 차이의 $\ell_2$ norm은 삼각부등식과 NNLS 최적성에 의해 $2E + A_0\sqrt{k}|q_g-q_0|$ 이하다. 여기서 $q_g$의 비교 곡선에 $A_0,b_0$를 그대로 쓰고 $f$의 $q$-Lipschitz 성질을 적용했다. 마지막 세 점에 $1-x$를 쓰면 위쪽 가지에서도 대칭 경계가 나온다. 더 작은 경계를 쓸 수 있다.

모든 후보가 공유하는 한 가지의 세 점에서 오차가 0이면 scale과 절편이 자유로워도 양의 scale의 $q$는 유일하다. 두 점만 있고 그 점들의 $f$ 값이 서로 다르면, 내부 $A_0,b_0>0$ 근처에서 $q$를 조금 바꾸고 두 선형식을 다시 풀어 같은 두 값을 얻을 수 있다. 따라서 점의 수와 간격 모두 중요하다. $A_0$가 작거나 $x_i$들이 몰리면 (4)가 커진다. 또한 $q_0$나 $q_g$가 허용 구간 밖이면 이 오차 보장은 적용되지 않는다. 논문에는 내재적인 curve separation을 제시하고, 실제 채택 판단은 현재 7점·3/3·signal·residual·profile 및 reference gate에 대해 보고한다. 조건을 독립적으로 뒷받침할 수 있는 다음 버전에서는 오차 한계 $E$와 grid 근사 비용을 만족하는 후보 집합을 쓰고, 목표 허용 오차보다 넓으면 보류하는 원리를 미리 고정할 수 있다. 현재 SSE 상대폭과 repeat bootstrap 폭은 형상·민감도 규칙이다. (4)는 진실에 대한 오차 여유가 있는 경우에 한해, 전체 절차에서 보고하고 오차 한계를 위반할 가능성을 제어한다. 보고한 경우만 조건으로 건 coverage나 실제 보고율의 하한은 별도다. [v1 profile과 abstention](../../../../src/phase2_density.py#L92) · [원고 부록 B](../../../../tex/aps/apssamp.tex#L943)

## 6. C2b · 배포할 때의 복원과 평가지표

**밀도 정확도에는 진폭과 좌표의 정보가 빠져 있다.** 고정한 native bank에서 반복 $r$의 후보 $c$의 모집단 hard coefficient NMSE를 $L_r(c)$라 한다. Coefficient는 decoder norm을 접고 evaluator의 signed correspondence로 맞춘다. $b_r$는 selection hard-MSE 선택기, $c_r(q)$는 align-split density가 $q$에 가장 가까운 실제 후보, $L_r^*=\min_c L_r(c)$는 같은 bank의 모집단 oracle이다. 단위 이진 교사에서 후보의 진폭을 $a$라고 하면, pooled coefficient risk의 분자는

$$
 E[HT(a-1)^2]+E[H(1-T)a^2]+E[(1-H)T].
\tag{5}
$$

이를 $q^\star$로 나누면 $L_r(c)$가 된다. 참 양성에서 $|a-1|\le\zeta$, 오탐에서 $a\le A_{\rm max}$라면 $L_r(c)\le \zeta^2+(A_{\rm max}^2 e_++ e_-)/q^\star$다. 이 식에서 $e_\pm$은 해당 후보의 오류 질량이다. 진폭과 대응의 보장을 추가로 얻어야 이 조건을 사용할 수 있다. 예를 들어 정확한 $D$와 같은 $H$를 둔 두 네이티브 모형의 상수 진폭을 1과 $M$으로 바꾸면 두 모델의 density, $U$ 기여와 decoder cosine은 동일하다. $\Pr(H=1)>0$이면 $M$을 늘려 hard coefficient risk를 임의로 키울 수 있다. 밀도에서 복원으로 이어지는 모든 보장은 이 차이를 허용하는 항이나 제약이 필요하다. [평가 계약 P2-B](../../../EXPERIMENT_PLAN.md#L197) · [finite amplitude witness](../../vg-sae-colab-continuation-20261013/MATCHED_AMPLITUDE_PROTOCOL.md)

**정책의 regret에 대한 충분조건.** 배포 후보를 미리 고정한 작은 밀도 구간에서 각각 다음 경계를 가정한다.

$$
 L_r(c)-L_r^* \le a_r+\omega_r\big(|\rho_r^{\rm pop}(c)-q_r^\dagger|\big).
\tag{6}
$$

$q_r^\dagger$는 예를 들어 recovery oracle의 native density이고, $\omega_r$는 비감소 함수다. $a_r$는 같은 count에서도 가능한 오차와 기하 차이를 포함한다. Candidate별 held-out 회복 곡선으로 반증 가능한 가정이다. 실제 배포에서
$|\hat q-q^\star|\le\varepsilon$, $|q^\star-q_r^\dagger|\le s_r$,
$|\hat\rho_r^A(c_r(\hat q))-\hat q|\le\delta(\hat q)$,
$|\hat\rho_r^A(c)-\rho_r^{\rm pop}(c)|\le\eta_A$라면, 삼각부등식으로 선택된 모델의 regret은
$B_r=a_r+\omega_r(\varepsilon+s_r+\delta(\hat q)+\eta_A)$ 이하다. 마지막 align 오차는 선택한 한 점에 대한 낙관적 점별 경계 대신 후보군에 동시 적용해야 한다. Align 자료로 bank를 확장하는 경우에는 그 경계의 선택 의존성을 다루거나 독립된 검증 자료가 필요하다.

보고와 배포를 모두 통과한 world의 지시자를 $D_{\rm go}$라 하고 나머지에서 $b_r$로 돌아가는 정책을 $P$라 하자. World별 평균을 윗줄로 표시하면 all-world paired benefit은 정확히

$$
 \mathbb E[\overline L(b)-\overline L(P)]
   =\mathbb E\!\left[D_{\rm go}\,
      \overline{L_r(b_r)-L_r(c_r(\hat q))}\right].
\tag{7}
$$

같은 oracle을 빼도 차이는 같다. 식 (6)의 조건이 모든 deploy에서 성립하면 (7)의 하한은
$\mathbb E[D_{\rm go}\,\overline{L_r(b_r)-L_r^*-B_r}]$다. 조건을 고확률 사건에서만 증명했다면 그 밖에서 배포의 초과 손실에 대한 항을 빼야 한다. 자유 진폭 모형에서는 실패확률만으로 기대 손실을 제어할 수 없다. 식 (7)은 학습 seed를 world로 늘리지 않고, 보고한 집단의 큰 이득이 전체 평균으로 얼마나 이어지는지 직접 나타낸다. Report/available 비율과 $q$ 오차, $|q^\star-q_r^\dagger|$, estimator·fallback 각각의 regret과 paired loss를 같이 남겨야 한다. 연속적인 density–risk 관계를 전제로 하지 않을 때는 같은 bank의 독립 test paired 차이가 C2b의 직접적인 falsifier다. [실험 계획 A6, P2-B](../../../EXPERIMENT_PLAN.md#L131)

Confirmation에서는 world별로 선택기를 고정한 뒤 test의 **제곱합 비율**을 계산한다. $L_r^*$의 finite-test 대응은 같은 test에서 최선 후보를 고르는 낙관적 기술 통계이며 배포 점수가 아니다. 기존 기준은 C2a에서 보고율·보고된 상대오차·전체 world의 within-20%-and-reported 및 각 cell의 보고율이고, C2b에서 all-world reconstruction-only 대비 NMSE 개선 $.02$와 paired 95% 상한 $<0$, $c_{\rm dec}$ 대비 악화 상한 $\le .02$를 함께 요구한다. 각 cell의 여섯 world는 power를 보장하지 않는다. C2a만 지지되면 생성밀도 추정에 관한 결과이고, C2b만 지지되면 선택 휴리스틱의 효용이다. 두 가설을 함께 지지하려면 두 자료가 모두 필요하다. [P2-B 사전 판정](../../../EXPERIMENT_PLAN.md#L205) · [논문 계획의 결과별 문장](../../../../PAPER_PLAN.md)

## 7. 선행 연구와 원고에 넣을 주장

**새로 주장할 수 있는 범위.** 기존 회귀의 Bernoulli 선택, free-energy bound, 두 조각의 template, 반복 선택으로 regularization을 택한다는 발상과 cross-seed Hungarian matching에는 선행 연구가 있다. 이 논문의 기여 후보는 input-specific affine gate와 nonnegative amplitude를 가진 VG-SAE에서, **조건부 hard 재학습 관측량의 bias·coverage·grid 조건을 명시하고 실제 native bank의 생성밀도와 all-world recovery 선택을 따로 시험하는 것**이다. 본 검토의 식 (1)–(4)와 coverage 명제는 그 전이를 평가하는 구체적인 정리 후보다. 새 정리의 우선권과 실제 학습에서의 전제 성립은 열린 상태다.

| 공개 1차 문헌에서 확인한 위치 | 원고에 반영할 내용 |
|---|---|
| Kappen–Gómez §2, 식 (3)–(9), Soh 등 v1 §II.2·§III.1.4·부록 A–B 식 (6), (9)–(13), (15), (17)–(25) | 원래 회귀에는 모든 관측치가 공유하는 하나의 selector가 있다. Soh의 $\langle m\rangle(1-\langle m\rangle)$는 데이터 실현들을 평균한 soft mask로 만든다. 아울러 원문 Fig. 3 설명에는 낮은 밀도의 VG·LASSO 선택 시각화인 Fig. 3(a,b)에 외삽을 사용했다는 제한이 있다. 부록 B의 normalized NNLS weights는 이 SAE에서 posterior 확률이나 interval로 유도되지 않았다. 그 mixture와 단일 $Af+b$ profile도 서로 다른 추정기다. [Kappen–Gómez 원문](https://arxiv.org/pdf/1109.0486) · [Soh 등 v1](https://arxiv.org/html/2509.06383v1) |
| Chanin–Garriga-Alonso v4 §3.3, 부록 F.1–F.2, §4와 Fig. 9–10 | 두 원자의 MSE 비교와 Top-$K$의 동시 활성·누락 사건에 대한 descent 논증을 그 가정에서 인용한다. 과다 선택의 근거, 고정폭 toy의 $c_{\rm dec}$ 최소, LM elbow와 probe의 동반은 각각 실험 해석이다. $c_{\rm dec}$ 최소만 쓰는 현재 comparator가 LM elbow recipe를 재현한다고 쓰지 않는다. JumpReLU 비교도 원문에 있으므로 논점을 L1에 대한 일반 정리로 돌리지 않는다. [저자본 v4](https://arxiv.org/html/2508.16560v4) · [ICML 2026 서지](https://proceedings.mlr.press/v306/chanin26a.html) |
| Liu–Roeder–Wasserman §3.2·Theorem 1, Meinshausen–Bühlmann §2·Theorem 1 | StARS의 edge instability $2\theta(1-\theta)$는 같은 pair functional의 두 배다. 부분표본 재추정과 sparse 쪽에서 regularization을 정하는 단조 envelope가 선행한다. Stability selection의 오선택 통제는 부분표본, noise variable exchangeability 및 random guessing 대비 조건을 쓴다. 고정 자료의 optimizer repeats와 정렬한 SAE 슬롯에는 그 조건을 따로 증명해야 한다. [StARS 원문](https://proceedings.neurips.cc/paper/2010/file/301ad0e3bd5cb1627a2044908a42fdc2-Paper.pdf) · [Stability Selection 저자본](https://arxiv.org/pdf/0809.2932) |
| Paulo–Belrose의 matching 방법·Fig. 2, Gerasimov 등 §4 식 (4)와 §6, *Toward Identifiable Sparse Autoencoders*의 sparse-code 식별 분석, *Neighbor Crowding* §3.2–3.3 | 방향의 유사도·anchor 재등장률·subspace 재현성·단일 fit의 geometry로 예측한 stability는 모두 이웃 선행 연구다. 입력별 hard occupancy의 profile에서 생성 count를 얻는 명제에는 추가 가정이 필요하다. 높은 반복 재현성도 정답 원자의 보장이 아니므로 geometry와 code error를 함께 확인한다. [Paulo–Belrose](https://arxiv.org/html/2501.16615) · [Gerasimov 등](https://arxiv.org/html/2606.12138) · [iSAE 저자본](https://arxiv.org/pdf/2605.31245) · [Neighbor Crowding 저자본](https://arxiv.org/html/2611.33182) |
| Fallah–Rozell §3의 shifted Laplace threshold, Velychko 등 Theorem 1 식 (6)–(7), Lu 등 §§3–4, Klindt 등 저자본 §§4–5.3 | 첫 세 논문의 latent 변수·목적함수·정상점 전제가 서로 다르다. VG-SAE의 finite conditional support와 hard readout을 비교 축으로 둔다. Klindt는 representation, sparse inference/dictionary recovery, interpretation의 단계 구분에 사용한다. 저자본의 fixed-$D$ 제곱오차+$L_1$ 문제는 coefficient에서 볼록하고, combinatorial $L_0$나 joint dictionary learning에는 다른 문제가 생긴다. Perspective의 상세 가정은 공개 저자본으로 확인했다. [Learned Thresholding](https://proceedings.mlr.press/v162/fallah22a/fallah22a.pdf) · [Entropy-Based ELBOs](https://proceedings.mlr.press/v238/velychko24a/velychko24a.pdf) · [VAEase](https://arxiv.org/html/2506.04859) · [Klindt 등 v1](https://arxiv.org/html/2503.01824v1) |
| Tubiana–Monasson 식 (1)–(2), Fig. 3, Hou–Huang 식 (1), (5)–(6) | RBM의 희소 연결확률 $p$, 강하게 켜진 은닉 수, visible occupation은 서로 다른 양이다. $L\sim1/p$는 희석 random RBM의 모형·극한에서 얻는다. Hou–Huang의 prior parameter $q$는 두 receptive field의 상관으로, posterior는 전역 weight를 대상으로 하고 두 모수의 Nishimori 조건을 유도한다. 이 직관은 VG에서 matched/mismatched prior를 비교할 동기를 준다. $E_{\rm opt}$의 $\widehat U$나 learned $\beta$를 그 질서변수나 균형 관계로 해석할 수 없다. [Tubiana–Monasson v2](https://arxiv.org/html/1611.06759v2) · [Hou–Huang v2](https://arxiv.org/html/1911.02344v2) |

**정보를 맞춘 대조.** 같은 VG bank에서 reconstruction-only, $c_{\rm dec}$, raw-$U$ minimum, $V_{\rm post}$ peak와 uniform control을 진행 순서 및 실패까지 함께 보고한다. Raw-$U$와 profile은 같은 retained targets를 사용한다. $c_{\rm dec}$는 어떤 직교 decoder에서도 0이어서 그 자체로 참 방향을 고를 수 없다. Same-bank 비교는 selector의 가치다. VG objective의 고유한 효과를 검증하려면 계획된 작은 RI-L1 bank에도 같은 repeat, reference, native-count, align/select/test 및 후보 예산 계약을 주고 양쪽 coverage를 공개한다. 고정된 $\beta,\gamma$에서 variance 또는 entropy만 바꾸는 대조는 배치 profile의 total effect를 분리한다. 그 경우에도 동일 목표의 ELBO라고 부를 수 있는 것은 full variance와 표준 entropy를 보존한 정규화 생성 대조다. [같은 bank와 L1 대조](../../../EXPERIMENT_PLAN.md#L131) · [SAELens와 VG의 normalization](../../../../REPRODUCTION_NOTES.md)

$X$와 생성계약을 **양쪽에 함께 허용하는** 보조 비교에는 known-noise trace 기준이 있다. Unit columns, 독립·동일 Bernoulli bits, 알려진 $K,\sigma$이면 과완비 random 교사에서도 $\operatorname{trCov}(X)=Kp(1-p)+d\sigma^2$다. $\Sigma_X$의 trace에서 이 값을 읽고 $p<1/2$ 가지로 뒤집을 수 있다. 짝차분 $W=(X_1-X_2)/\sqrt2$의 $\|W\|^2$로 미지 오프셋을 제거한다. $\nu=p(1-p)$, $G=D_*^\top D_*$로 두면, 독립 차분 bit의 2차·4차 모멘트가 $\nu,\nu/2$이므로

$$
 \operatorname{Var}\|W\|^2 = K(\nu/2-\nu^2)
   +2\nu^2(\|G\|_F^2-K)+4\sigma^2K\nu+2d\sigma^4 .
$$

$W=D_*B+\sigma Z$를 전개하면 첫 두 항은 $B^\top G B$의 대각·비대각 분산이다. $B$에 조건을 건 선형 잡음 항의 분산을 평균하면 $4\sigma^2E\|D_*B\|^2$이고 Gaussian 제곱항과의 공분산은 홀수 적률이 0이어서 사라진다. 원시 입력을 주는 비교가 O/R family 모두에서 유용한 이유들 중 하나다. 이 식에서는 geometry가 분산에 남고, 20:43 직교 표본오차 보장은 그 특수한 경우다. 미지 잡음 또는 의존하는 bit에는 추가 식별 조건이 필요하다. 기존 직교 BSC와 raw-$X$ 회복 정리는 정보를 공급한 양성 대조로만 인용하고, native C2a의 mask 관측량은 유지한다. [이전 직교 짝차분과 모집단 식별 증명](../../vg-sae-theory-audit-20261201/IDENTIFICATION_PROOFS_KO.md)

## 8. 원고 수정 순서와 확인할 조건

1. **§III와 §V A–B.** 현재 명칭과 모형을 유지하면서 conditional posterior의 정규화, Gaussian likelihood의 정규화, learned/profiled/fixed precision의 결과를 각각 명시한다. 본문에 $-\partial_\gamma\mathbb EN$과 variance 교정의 적용 범위를 두고, 고정 batch Hessian과 finite-precision counterexample은 부록에 배치한다. 같은 방향의 단위 진폭 대조, 반대방향 원자의 count-ambiguity, Stein–local-flip 조건은 서로 다른 계약을 표로 남긴다.
2. **§IV와 §V C–D.** 원고 §IV에 $E_{\rm opt}$ 조건부 추정 대상과 식 (1)–(4)의 주장 및 가정 목록을 넣는다. 표나 캡션에는 coverage 실패, oracle alignment disagreement, 교차 오류와 이질성, profile의 가로축 간격을 넣는다. 동일한 density가 stable-correct와 stable-wrong에서 나올 수 있다. 참값을 사후에 열어 한 조건이라도 깨지면 그 오차항을 남긴다. 합쳐진 profile residual이나 reference 일치만으로 전제 성립을 판정하지 않는다. 21-fit·9-fit 진단, fresh reset의 erroneous-source 복원 0/3, learned-state exact gate와 frozen sign flip의 음성 결과, common-field soft의 24/24 보류를 짧은 부록에 인용한다. 모두 재사용한 개발 자료이므로 confirmation의 독립 world 수와 분리한다. [이관 후 상태 감사](../../vg-sae-colab-continuation-20261003/RESEARCH_STATE_AUDIT.md)
3. **다음 개발 version의 진입 판단.** 우선 조건은 새 bank의 공통 native 지지점과 세 점씩의 분리 여유, 4k/8k full-curve 민감도, 식 (1)의 편향이 목표 오차 이내인지다. 개발 자료의 truth 진단은 전제를 검토하는 데 사용하고, 확증 truth와 test는 잠근 뒤 평가한다. 개발에서 이미 사용한 31001을 untouched라고 쓰지 않는다. 실제 BR5의 측정 문제를 해결하고 version 및 bank·budget·대조를 동결한 뒤에만 36-world 설계와 small L1을 적용할 수 있다. Exponential amplitude, frequency skew, dictionary overlap은 각각 한 요인을 바꾸는 transfer로 유지한다. Support co-firing 조작은 별개의 후속이다. 실제 C2b의 개선 여부는 식 (7)의 독립 paired 결과로 판단한다. 정리로 개선을 보장하려면 (6)에 더해 배포율과 fallback 대비 이득이 필요하다. 물리학 중심 투고에서는 유한 조건부 응답과 optimizer variability의 차이, ML 중심 투고에서는 동일 bank의 선택 효용을 각각 주요 결과에 배치한다. 현재 초록에는 지정 grid에서 측정할 수 없었다는 결과와 C2a/C2b 미검증 상태를 유지한다. [후속 계획](../../vg-sae-colab-continuation-20261003/NEXT_RESEARCH_PLAN.md) · [통합 원고 계획](../../../../PAPER_PLAN.md)

수식·결과의 기준은 deepstat의 작업 트리(HEAD `00d09de5d2c802fd91409a530ea054d9ca3ae848`)에 있는 현재 `tex/aps/apssamp.tex`와 `apssamp.bib`, 현재 native 소스, 원래 실행의 protocol·freeze·결과 기록이다. 이관본의 분석 증거는 merged `project/`와 원본 manifest를 따른다. 9월 30일 문헌 기록은 버전과 접근 깊이를 보여 준다. Nature Perspective의 세부 식과 ICML의 Appendix F는 공개 저자본을 읽었으므로 출판사 원문과의 문장별 동일성은 주장하지 않는다. ARIS의 가정·반례 점검과 논문 작성, Scientific Agent Skills의 주장–근거 검토, 물리 스킬의 관측량·단위·극한 검토를 적용했다. 스킬 인용은 검토 절차의 출처다. 현 작업은 이론 증명과 기존 기록의 독해이며 새 학습, 자료 분석 또는 수치 검증을 포함하지 않는다. [원고 참고문헌](../../../../tex/aps/apssamp.bib) · [9월 30일 문헌 manifest](../../vg-sae-physics-literature-20260930/aris/SOURCE_MANIFEST.json) · [이관 안내](../../../../research-import-20261002T131813Z/START_HERE_KO.md) · [Kassis 등 arXiv:2609.00065](https://arxiv.org/abs/2609.00065)
