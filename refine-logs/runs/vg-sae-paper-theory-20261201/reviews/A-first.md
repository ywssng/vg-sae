# VG-SAE 논문 이론 검토 A

2026-12-01 · 독립 1차 검토 · 20:43 이론 감사 이후 별도 원고 검토

**VG-SAE의 조건부 자유에너지와 반복 학습을 이용한 밀도 추정을 한 논문에 남길 수 있다.** 현재 증거가 지지하는 것은 조건부 모형의 유도, 여러 추론·복원 지표가 갈라지는 기전, 그리고 v1 측정의 공통 밀도점 부족이다. 추가할 이론은 실제 v1 프로파일이 언제 생성밀도에 가까워지는지 밝히는 정리와, 같은 일곱 목표점을 덮고도 생성밀도가 식별되지 않는 반례다. 밀도를 얻은 뒤 선택한 체크포인트가 더 잘 복원한다는 결론에는 별도 조건이 필요하다. [현재 원고](../../../../tex/aps/apssamp.tex) · [연구 계약](../../../../idea-stage/docs/research_contract.md) · [1차 검토 범위](../SCOPE.md)

## 1. 원고에서 유지할 C1과 그 한계

**조건부 자유에너지.** $y=x-b,\ u_j=a_j(x)d_j,\ N(s)=\sum_js_j$로 놓고 한 입력에서 진폭과 사전을 고정한다. 곱 베르누이 $Q$에서는
$$
E_Q\tfrac12\|y-\textstyle\sum_j s_ju_j\|^2
=\tfrac12\|y-\textstyle\sum_j m_ju_j\|^2+
\tfrac12\textstyle\sum_j m_j(1-m_j)\|u_j\|^2.
$$
일반 $Q$라면 우변에 비대각 공분산 항을 더한다. 표준 엔트로피 계수 1에서 선택 비용은 $\gamma\sum_jm_j+L\log(1+e^{-\gamma})-\sum_j H(m_j)=D_{\rm KL}(Q\|P_\gamma)$다. Soh v1의 식 (6)은 $+\gamma$를 주므로 인쇄된 식 (9), (13)과 부호가 어긋난다는 현재 원고의 지적이 맞다. 고정 $\gamma$의 학습에서는 prior 정규화항이 상수다. $\gamma$를 직접 학습하는 다른 정책에서는 이 항을 포함해야 한다. 그때 고정 인코더의 정상조건은 $\sigma(-\gamma)=E_{X,j}m_j(X)$이며, 우변이 참 발생 확률이라는 전제는 별도로 필요하다. 주어진 사전 기대 개수 $k_0$를 폭 $L$에서 보존하는 설정은 $\gamma=\log[(L-k_0)/k_0]$다. v1의 field sweep과 구분한다. [모형 코드](../../../../src/sae_model.py#L223) · [Kappen–Gómez §2 및 §4](https://link.springer.com/article/10.1007/s10994-013-5427-7) · [Soh v1 §II.2, 식 (6)–(13)](https://arxiv.org/html/2509.06383v1)

$p_c(s|x)\propto e^{-\{\beta\|y-\sum_js_ju_j\|^2/2+\gamma N(s)\}}$에 대해 $F(Q)+\log Z_c=D_{\rm KL}(Q\|p_c)$다. 이때 $Z_c$는 $s$에 대한 합이다. 예를 들어 일차원에서 $b=0,\ d_1=1,\ a(x)=\operatorname{softplus}(x)$이면 $s=1$ 가우스 인자는 $x\to+\infty$에서 양의 상수에 수렴한다. 양의 사전질량을 곱해 $s$를 합한 함수는 $x$에 대해 적분 불가능하다. 고정 $\beta$조차 네이티브 손실을 정규화된 생성 ELBO로 읽을 근거를 주지 않는다. 진폭이 외생적으로 고정된 대조 모형에서는 정규화된 우도를 쓸 수 있다. [원고의 조건부분포와 KL 항등식](../../../../tex/aps/apssamp.tex#L344) · [Wainwright–Jordan 명제 3.1 및 §5](https://www.stat.berkeley.edu/~jordan/649.pdf)

**상호작용, 반응, 단위.** 지수의 에너지에서 $J_{ij}=\beta u_i^\top u_j$다. $s_{-(i,j)}$를 고정한 두 비트의 교차 승산비는 $e^{-J_{ij}}$다. 양의 겹침은 이 조건에서 동시 활성을 억제한다. 여러 원자가 상호작용하는 경우 나머지 비트까지 평균한 공분산의 부호는 이 식만으로 정해지지 않는다. 유한 모형에서 다른 변수를 고정하면 $-\partial_\gamma E_cN=\operatorname{Var}_c(N)$이다. 내부의 양의 정부호 MF 가지에서만 암묵미분으로 $\mathbf1^\top\mathcal H^{-1}\mathbf1$을 얻는다. 정확한 분배함수는 유한 실수 필드에서 해석적이다. 최적화 가지 교체, hard threshold, 재학습 곡선의 급변에는 각각 다른 설명이 필요하다. $\gamma$는 무차원이고 $\beta$는 입력 단위의 역제곱이다. 생성 잡음과의 비는 $\beta\sigma^2$로 비교한다. 입력·편향·사전과 두 인코더를 함께 회전하면 같은 조건부 문제를 얻는다. 이 대조는 Adam 궤적이나 사전 원소별 희소성의 불변성을 보장하지 않는다. [반응 및 회전](../../../../tex/aps/apssamp.tex#L400) · [물리 대조의 원래 범위](../../vg-sae-physics-literature-20260930/PHASE1_PHYSICS_BRIDGE.md) · [Wainwright–Jordan 명제 3.1](https://www.stat.berkeley.edu/~jordan/649.pdf)

**정밀도 정책.** $R=E_{X,Q}\|X-\widehat X(S)\|^2$이면 공통 정밀도의 정규화 항은 $\beta R/2-(d/2)\log(\beta/2\pi)$다. $R>0$에서 공통 최적값은 $\beta=d/R$다. 구현의 profiled 모드는 매 미니배치의 $R_\mathcal B/d$를 바닥값으로 자른 뒤 로그를 취한다. 바닥값 위의 Jensen 차이와 바닥값 아래의 flat tail을 따로 설명해야 한다. 정밀도를 상한에서 제한한 likelihood의 선형 tail과도 다르다. 고정 유한 $\beta$에서는 $R\ge0$이고 선택 KL도 음이 아니어서 목적값은 아래로 유계다. 공통 학습 $\beta$에는 그런 결론이 없다. $D=I,\ b=-t\mathbf1,\ m_j=\sigma(t),\ a_j=\operatorname{softplus}(X_j+t)$를 쓰면 관측 위험은
$$
 (1-\sigma(t))E\|X+t\mathbf1\|^2+
 \sigma(t)\sum_j E[\operatorname{softplus}(-X_j-t)^2]\longrightarrow0 .
$$
둘째 항은 가우스 혼합에서 $e^{-2t}\sum_j E e^{-2X_j}$ 이하이고, 고정 유한 $\gamma$의 선택 KL은 유계다. 따라서 $\beta=d/R$를 따르는 경로에서 목적값은 $-\infty$로 간다. 유한한 체크포인트에서 이 경로를 실제로 밟았다는 증거는 별개다. [실제 precision 분기](../../../../src/sae_model.py#L251) · [선행 감사의 발산 증명](../../vg-sae-theory-audit-20261201/THEORY_REVIEW_KO.md)

**정밀도를 맞춘 뒤에도 남는 진폭 문제.** 직교 정답 사전과 참 편향을 고정하고 $v_j=d_j^\top(X-b)$라 하자. 게이트를 고정하면 진폭 의존 에너지는 $m_j(a_j-v_j)^2/2$와 진폭 무관항으로 쓸 수 있다. $a_j=1$을 $a_j(t)=\operatorname{softplus}(\log(e-1)+t(v_j-1))$, $0<t\le1$로 바꾸면 $v_j\ne1$일 때 $1$에서 $v_j$ 쪽으로 이동하며 둘 사이에 남는다. 유한 시그모이드 $m_j>0$이고 $v_j$가 비퇴화 가우스 혼합이면 모든 고정 양의 $\beta$에서 기대 목적값이 엄격히 내려간다. 게이트와 hard support는 그대로다. 이 일반화는 고정 사전·편향·게이트에서 단위 진폭점의 목적값에 관한 것이다. hard NMSE의 반대 방향 변화는 저장된 두 matched 사례의 별도 인증을 인용한다. 더 넓은 점별 함수족에서 $a_j=(v_j)_+$를 허용하면 $m_j=\sigma(\beta(v_j)_+^2/2-\gamma)$가 된다. $\gamma>0$에서 hard 임계값은 $\sqrt{2\gamma/\beta}$이며 단위 진폭의 $1/2+\gamma/\beta$보다 작거나 같다. 차이는 $(\sqrt{\gamma/\beta}-1/\sqrt2)^2$다. 이 마지막 계산은 완화된 점별 최적화의 설명이며 아핀 인코더가 그 로짓을 표현하거나 달성한다는 정리가 아니다. [동일 support의 matched-precision 원본 계약](../../vg-sae-colab-continuation-20261013/MATCHED_AMPLITUDE_PROTOCOL.md) · [인증 결과와 freeze](../../vg-sae-colab-continuation-20261013/CONTINUATION_REPORT_KO.md)

**정규화된 양성 대조의 범위.** 고정 단위 진폭, $D\in O(L)$, 독립 비트 $0<p_j<1/2$, 공통 등방 가우스 잡음과 상수 편향을 둔다. 후보마다 정확한 사후가 곱으로 인수분해되고 아핀 게이트가 표현한다. 모집단 음의 ELBO에서 참 분포의 엔트로피를 빼면 입력 법칙의 KL과 평균 사후 KL의 합이다. 참 모형이 두 항의 0을 동시에 달성한다. 서로 다른 $p_j$를 허용해도 모든 전역 최적점은 양의 열 순열까지 모수를 복원한다. 유계 이산 신호이므로 방향별 log-mgf의 이차 성장률로 $\sigma^2$가 정해진다. $\operatorname{Cov}(X)-\sigma^2 I$의 고윳값 $p_j(1-p_j)$과 $p_j<1/2$로 각 고유공간의 확률을 정한다. 같은 고윳값의 공간에서 세 번째 누율은 공통 양수 $\kappa=p_j(1-p_j)(1-2p_j)$를 곱한 $\sum_{j}d_j^{\otimes3}$이다. 같은 텐서를 나타내는 다른 후보 열 $u$로 세 번 수축하고 $\kappa$를 나누면 $1=\sum_j(u^\top d_j)^3\le\sum_j(u^\top d_j)^2=1$이다. 등호는 한 성분이 $+1$일 때만 가능하다. 평균으로 편향을 얻는다. 이는 기존 homogeneous 정규화 대조의 모집단 확장이며, G1의 유한 최적화 성능이나 네이티브 C2의 근거와 구분한다. [BSC 원 논문 §2, 식 (1)–(2), (8)](https://doi.org/10.1007/978-3-642-15995-4_56) · [Drefs 등 §3.1의 BSC 모형](https://jmlr.org/papers/volume23/20-233/20-233.pdf) · [기존 homogeneous 및 과완비 식별의 가정](../../vg-sae-theory-audit-20261201/IDENTIFICATION_PROOFS_KO.md)

## 2. C2a 정리 후보: 참 밀도에 대한 근사 프로파일 경계

### 관측량과 구조 오차

교사 세계, 고정 훈련자료, align 패널, 독립 reference bank를 $\mathcal C$에 고정한다. 반복 하나는 동일 초기화와 배치 순서를 공유하는 전 field bank다. target $t$마다 반복 자체의 bank에서 align 밀도로 가장 가까운 native checkpoint를 고르고 고정 reference에 정렬한다. 참 열에 대한 일대일 대응이 있는 경우를 먼저 다룬다. 새 행의 참 비트 $T$, 반복에 조건부하지 않은 발화 성향 $\pi_t(x,j)=\Pr_{\rm opt}(H_t(x,j)=1\mid x,j,\mathcal C)$, 균등한 슬롯 $j$, $q=\Pr(T=1)\in(0,1)$를 둔다. native hard mask $H=\mathbf1[m>.5]$를 사용한다. $q^\star=L_0^\star/L$은 세계의 모집단 값이고, evaluator가 같은 식을 고정 select 패널에 적용하면 실현된 값 $q_B$를 얻는다. 한 행 안 비트나 서로 다른 target의 반복 결과가 독립일 필요는 없다. [원고의 native matching 및 프로파일](../../../../tex/aps/apssamp.tex#L441) · [A1–A5](../../../EXPERIMENT_PLAN.md)

오탐·미탐 **질량**을 $e_+=E[(1-T)\pi]$, $e_-=E[T(1-\pi)]$, 부류 내 이질성을 $V=E[\operatorname{Var}(\pi\mid T)]$로 쓴다. $\rho=E\pi=q+e_+-e_-$, $U=E[\pi(1-\pi)]$다. 두 부류 평균은 $(\rho-e_+)/q,\ e_+/(1-q)$다. 따라서 $f$를 원고의 두 포물선 템플릿이라 하면 정확히
$$
U-f(\rho;q)=
\begin{cases}
  2\rho\,e_+/q-e_+^2/[q(1-q)]-V, & \rho\le q,\\
  2(1-\rho)e_-/(1-q)-e_-^2/[q(1-q)]-V, & \rho\ge q .
\end{cases}
$$
첫 식은 $U=\rho-E\pi^2$에 부류 평균과 분산을 대입한다. 두 번째는 $(T,\pi)$를 $(1-T,1-\pi)$로 바꾸면 얻는다. $\rho=q$에서는 $e_+=e_-$여서 두 식이 같다. 각 가지에서 반대 방향 오류 질량을 $e$라 하면
$$
 -V-e\ \le\ U-f(\rho;q)\ \le\ 2e-V .
$$
아래 가지에서 양의 항을 $[\rho^2-(\rho-e)^2]/q\le2e$, 음의 항의 크기를 $e^2/(1-q)\le e$로 쓰면 경계가 확인된다. 위 가지도 대칭이다. 양쪽 오류와 이질성이 상쇄될 수 있으므로 작은 템플릿 잔차를 이 조건들의 검증에 쓰면 순환한다. $\rho=q$일 때도 오탐과 미탐의 **차이**만 0이다. 평균 발화 빈도가 서로 다른 교사라도 $V=0$일 수 있고, 반대로 동일 $p$ 교사에서도 $V>0$일 수 있다. [Soh v1 식 (17)–(23)](https://arxiv.org/html/2509.06383v1) · [기존 원고의 이질성 식](../../../../tex/aps/apssamp.tex#L489)

이 식의 $H$를 추상적인 참 열 정렬로 정의했다면 실제 reference 정렬의 오차를 더한다. 같은 반복을 두 정렬로 짝지어 순서가 다른 hard 비트의 평균 비율을 $d_{\rm al,t}$라 하자. $\rho_t$는 전체 슬롯을 유지하는 순열에서 불변이다. $p(1-p)$가 $[0,1]$에서 1-Lipschitz이므로 $U_t$의 변화는 $E d_{\rm al,t}$ 이하이다. 양의 참 열 사이 최소 유클리드 거리 $\Delta>0$를 두고, 단위 열인 reference와 한 반복의 모든 열이 각각 어떤 동일한 참 일대일 대응에서 오차 $\epsilon_0,\epsilon_r$ 이내라고 하자. $\epsilon_0+\epsilon_r<\Delta/2$라면 정답 거리보다 모든 오답 거리가 크므로 signed cosine의 각 행에서 정답이 유일하며 Hungarian 해도 맞는다. 이는 **충분조건**이다. 실제 anchor 점수, 높은 cosine, 대체 anchor의 비슷한 결과는 참 열 근접성을 직접 보이지 않는다. 타깃마다 같은 공통 순열을 바꾸는 자유는 $U$에 영향이 없다. [정렬 코드](../../../../src/phase2_density.py#L33) · [Nelson 등 정의 3.3 및 정리 3.6](https://arxiv.org/pdf/2605.31245)

양의 비퇴화 가우스 잡음에서는 $T=0,1$의 조건부 입력 밀도가 서로 절대연속이다. 새 행을 보는 truth-free 게이트가 $e_+=0$이면 $\pi=0$ a.e.이고, $e_-=0$이면 $\pi=1$ a.e.이다. 다른 참 비트까지 공급하는 검정에서도 $a=\Pr(H=1\mid T=0)$일 때 power는 $\Phi(\Phi^{-1}(a)+\|d_j\|/\sigma)$ 이하이다. 이는 잔차를 $d_j$에 사영한 두 정규 평균의 단순 검정이다. 따라서 비자명한 한쪽 무오류는 유한 패널에서 관측하거나 무잡음 대조로 쓸 수 있다. 모집단 주장은 위의 근사 경계를 써야 한다. [이전 증명의 적용 조건](../../vg-sae-theory-audit-20261201/IDENTIFICATION_PROOFS_KO.md#1-한쪽-오류가-정확히-0일-조건) · [Dong–Roth–Su §2의 가우스 검정력 곡선](https://arxiv.org/html/1905.02383)

### 반복과 입력 패널의 오차

고정 $\mathcal C$에서 whole-bank 반복 $R\ge2$개가 iid이고 select 행 $B$개가 iid이며 두 표본이 서로 독립이라고 가정한다. 각 target의 최근접 선택과 reference 정렬을 **통과 여부를 보기 전** 정의한다. 예를 들어 target을 놓친 완전한 bank에도 최근접 checkpoint는 있다. $\hat\rho_t$는 native 비트 평균, $d_B$는 한 쌍의 모델에서 동일 행·슬롯에 대한 비트 불일치 평균이다. 구현의 보정항은 정확히
$$
 \hat U_t=\frac1{\binom R2}\sum_{r<s}\frac{d_B(H_{rt},H_{st})}{2}.
$$
한 행·슬롯에서 1이 $k$개라면 불일치 쌍 수가 $k(R-k)$인 데서 따른다. 고정 패널에서 반복에 대한 기대값은 $U_{B,t}=E_{B,j}\pi_t(1-\pi_t)$이고, 패널까지 평균하면 $U_t$다. 반복 확률이 서로 다르면 이 보정만으로 공통 성향의 분산을 추정할 수 없다. 예를 들어 독립이나 이분산인 비트의 기대 표본분산은 평균 Bernoulli 분산에 $\sum_r(\pi_r-\bar\pi)^2/(R-1)$을 더한 값이다. reference까지 평균하거나 $E_{\rm joint}$를 쓰면 조건과 대상 법칙을 다시 명시한다. Alternative reference가 ensemble 구성원도 바꾸는 BR4는 anchor의 단독 개입이 아니다. [보정과 soft 분해의 실제 코드](../../../../src/phase2_density.py#L69) · [BR1 및 BR4](../../../EXPERIMENT_PLAN.md) · [Hoeffding 1963 §5, 식 (5.2)–(5.3)](https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf)

$M$개 사전 target 전체에 대해 확률 $1-\alpha$ 이상으로
$$
\begin{split}
 |\hat\rho_t-\rho_t|&\le\epsilon_\rho
 =\sqrt{(R^{-1}+B^{-1})\log(4M/\alpha)/2},\\
 |\hat U_t-U_t|&\le\epsilon_U
 =\sqrt{(R^{-1}+(4B)^{-1})\log(4M/\alpha)/2}.
\end{split}
$$
전체 repeat 하나를 바꾸면 양쪽 통계의 변화는 $1/R$ 이하이다. $U$에서는 그 반복에 닿는 $R-1$개 항의 값이 각각 최대 $1/2$ 바뀐다. 행 하나의 변화량은 각각 $1/B,\ 1/(2B)$ 이하이다. 이 민감도를 Doob martingale에 쓰고 각 조건부 증가량에 Hoeffding lemma를 적용한 뒤, 두 양측 편차에 합집합 경계를 취한다. 이 경계의 독립 단위는 $R+B$개의 두 종류 관측이다. $RBL$이나 $\binom R2$를 독립 데이터 수로 쓸 수 없다. iid select 행의 표본 $q_B$와 모집단 $q^\star$의 차이는 별도로 행별 비트 평균에 대한 Hoeffding 경계 $2e^{-2Bz^2}$로 제어한다. 이는 worst-case 식으로, 기존 $R=3,5$에서 유용한 반경이라는 주장은 없다. [McDiarmid의 bounded-differences 법](https://doi.org/10.1017/CBO9781107359949.008) · [Hoeffding 1963 정리 2 및 식 (4.1)](https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf) · [Owen §1–2, crossed resampling의 비교](https://arxiv.org/pdf/0712.1111)

이 동시 사건에서 coverage, drift, 중복 제거로 남은 임의의 부분집합에 아래 결정론적 경계를 적용할 수 있다. 이 절차는 통과한 세계만 놓고 $1-\alpha$의 조건부 확률을 보장하지 않는다. 하나의 target에서 고정 패널에 조건을 걸고 모든 run이 통과했다는 사건을 다시 조건에 넣으면, run별 통과 사건이 분리되는 경우에도 각 반복이 통과한 bank 법칙으로 바뀐다. 여러 target을 골라 보고하는 경우에는 더 복잡하다. 따라서 무조건 조건부-$\mathcal C$ 목표의 동시 경계를 우선 쓴다. 또한 한 가지 안에 $\hat\rho$가 확실히 남아 있을 때도 $E f(\hat\rho;q)=f(\rho;q)-\operatorname{Var}(\hat\rho)/q$가 아래 가지에서 성립한다. 위 가지의 분모는 $1-q$다. $\hat U$의 불편성이 프로파일 잔차나 $\hat q$에 이전되지 않는다. $R=5$ repeat bootstrap은 seed 감도 점검이다. [A5의 drift, bootstrap, 선택 순서](../../../EXPERIMENT_PLAN.md)

### 실제 달성 밀도에서의 프로파일 분리

유효한 실제 $x_i=\hat\rho_{t_i}$를 오름차순으로 두고 $y_i=\hat U_{t_i}$라 하자. $n\ge7$이고 $q^\star$와 적합에 허용된 모든 $u$ 아래에 공통으로 세 개의 서로 다른 $x_i$, 위에도 세 개가 있다고 하자. v1의 strictly-three 양쪽 조건에 의해 가장 낮은 세 점과 높은 세 점을 쓸 수 있다. 단 $q^\star$도 그 사이에 있어야 한다. 각 세 점의 이차차분을 $\ell_-(y),\ell_+(y)$로 표기한다. 세 점 $I$에서 연산자는 $\ell_I(y)=\sum_{i\in I} y_i/\prod_{k\in I,\ k\ne i}(x_i-x_k)$다. 이차식에 적용하면 이차항의 계수이고 상수·일차항을 지운다. $s(u,A,b)=A f(x;u)+b$의 두 계수는 $-A/u,\ -A/(1-u)$다. 따라서
$$
  [u\ell_--(1-u)\ell_+]s(u,A,b)=0
$$
이고, $s_\star=s(q^\star,A_\star,b_\star)$에 같은 연산을 적용하면 $A_\star(q^\star-u)/[q^\star(1-q^\star)]$다. 특히 $A_\star>0$이면 동일한 곡선을 다른 $u$로 표현할 수 없다. 자유 척도 $A$와 상수 $b$를 허용해도
$$
 \inf_{A,b\ge0}\|s_\star-s(u,A,b)\|_2
 \ \ge\
 \frac{A_\star|u-q^\star|}
 {q^\star(1-q^\star)\|u\ell_--(1-u)\ell_+\|_2}
$$
다. 분모의 노름은 관측된 $x$에서 계산 가능한 선형 연산자 노름이다. 점이 한 곳에 몰리면 커진다. 곡선 값이 잡음 없이 정확하다면 두 음의 이차항 계수의 절댓값 $C_-,C_+$에서 $q=C_+/(C_-+C_+)$를 얻는다. 한 가지 안에서도 공통 세 점이 있으면 일차항과 이차항의 비로 $q$가 식별된다. 그러나 이 사실은 관측되지 않은 가지에 대한 v1의 coverage 요건을 없애지 않는다. [v1의 NNLS 및 허용 후보 규칙](../../../../src/phase2_density.py#L92)

공통 $A_\star>0,b_\star\ge0$에 대해 모집단 잔여 오차가 각 target에서 $|U_t-A_\star f(\rho_t;q^\star)-b_\star|\le\eta_t$라고 하자. 물리적으로 직접 근거가 있는 선택은 $A_\star=1,b_\star=0$과 앞의 오류·이질성·정렬 경계다. 자유 $A_\star,b_\star$로 더 작은 오차를 쓰려면 별도 근거가 필요하다. $f$는 각 가지의 편미분 절댓값이 1 이하이고 접점에서 연속이라 $\rho$와 $q$ 각각에 대해 1-Lipschitz이다. 그러므로 관측 $x$에서 $E_0=\|(\eta_{t_i})_i\|_2+\sqrt n(\epsilon_U+A_\star\epsilon_\rho)$이면 $\|y-s_\star\|_2\le E_0$다. 가장 가까운 **허용** 격자 후보의 거리를 $g$라 한다. $g$가 격자 반 간격 이하라는 주장은 양쪽 조건과 탐색 범위에 여유가 있을 때만 성립한다. 최소 잔차는 $E_0+A_\star\sqrt n\,g$ 이하이다. 위의 분리식과 삼각부등식으로, v1이 보고한 최소점 $\hat q$는
$$
 |\hat q-q^\star|\le
 \frac{q^\star(1-q^\star)K_x}{A_\star}
 \bigl(2E_0+A_\star\sqrt n\,g\bigr),\qquad
 K_x=\max_{u\ {\rm allowed}}\|u\ell_--(1-u)\ell_+\|_2 .
$$
이를 상대오차 기준으로 나누려면 $q^\star>0$를 사용한다. SSE가 최적 SSE에 $k$를 더한 값 이내인 후보에서는 괄호를 $E_0+\sqrt{(E_0+A_\star\sqrt n\,g)^2+k}$로 바꾼다. 이는 근최적 집합이 어디까지 퍼질 수 있는지 제어한다. 연결성이나 현행 폭·boundary gate 통과, bootstrap 유효성은 따로 확인해야 한다. 상대 SSE와 좁은 프로파일만으로 $q^\star$에 대한 신뢰구간은 생기지 않는다. 이 정리는 $\eta_t,K_x,A_\star,g$를 명시하고 검증할 수 있게 해 주며, 실제 학습 bank가 그 조건을 달성했다는 결론을 포함하지 않는다. 패널에서 계산한 구조 오차를 쓰는 버전에서는 $q_B$ 대상으로 먼저 적용한 뒤 $|q_B-q^\star|$를 지불한다. [원고의 프로파일과 보류 규칙](../../../../tex/aps/apssamp.tex#L518) · [고정된 개발 기준](../../../EXPERIMENT_PLAN.md)

## 3. v1에서 성립하는 세 가지 불가능성

**반복 수를 늘리면 공통점이 사라질 수 있다.** 세계·훈련자료·align 패널을 고정하고 $J$를 사전 target의 일곱 개짜리 부분집합이라고 하자. 한 무작위 반복의 bank가 $J$의 모든 target을 align 허용차 안에서 덮을 확률을 $p_J$라 하면, 고정 reference에서
$$
 \Pr(\text{공통점}\ge 7)
 \ \le\ \sum_{|J|=7} \mathbf1\{\text{reference가 }J\text{를 덮음}\}p_J^R.
$$
한 집합을 모든 반복이 덮을 확률은 whole-bank 독립성으로 $p_J^R$이고, 나머지는 합집합 경계다. 각 target의 사건 간에는 독립성이 필요 없다. drift나 density dedup은 왼쪽을 더 작게 만든다. 모든 해당 $p_J<1$이면 고정된 bank 정책에서 $R\to\infty$로 갈수록 보고 확률이 0으로 간다. 반대로 정해 둔 $J$의 미포함 확률이 bank 예산과 함께 $\epsilon_R$로 감소하면 $R\epsilon_R\to0$은 반복들의 공통 coverage에 충분하다. reference 및 뒤의 gate는 별도다. 따라서 유효 범위의 폭, 범위 안의 hole, 반복 수를 같은 축으로 다루면 안 된다. 현재 orthogonal bank는 아래 범위 밖을 놓쳤고 random bank는 넓은 범위 안의 hole을 놓쳤다. 둘째 결과는 저장된 field 사이의 수학적 불연속을 입증하지 않는다. [완료된 bridge와 범위 진단](../../vg-sae-cloud-20260930/BRIDGE_RESULT.md)

반대로 어떤 target이 한 run의 연속 population density 경로 안에서 bracket되고, 그 경로가 필드에서 $K_\gamma$-Lipschitz이며 최대 grid 간격이 $h_\gamma$라면 실제 학습할 가장 가까운 grid control의 밀도 오차는 $K_\gamma h_\gamma/2$ 이하이다. 중간값 정리로 정확한 교차 필드가 있고 그 필드의 양쪽 grid 끝 중 하나가 $h_\gamma/2$ 이내이기 때문이다. 후보 전체의 align 밀도 오차가 $a$, select 밀도 오차가 $s$로 동시에 제한되면 $K_\gamma h_\gamma/2+a\le\delta(t)$, $a+s\le2\delta(t)$로 native coverage와 drift 통과가 충분하다. 각 반복과 reference에 적용하고 distinctness와 양쪽 조건은 따로 본다. 이 조건은 범위 확장과 해상도 개선 중 어떤 것이 필요한지 명시한다. 재학습 응답의 연속성·기울기 상한은 현재로서는 검증해야 할 전제다.

**올바른 안정성도 신호를 지울 수 있다.** 각 target에서 모든 반복의 hard mask가 공통 결정 $H_t^0$에 평균 불일치 $\delta_t$ 이내이면 $U_t\le\delta_t$다. 두 반복 간 불일치의 절반에 삼각부등식을 적용하면 된다. 따라서 전체 곡선의 coverage가 충분해도 더 긴 학습이 공통 hard code로 수렴하면 hard-between의 모집단 진폭은 0으로 간다. 예를 들어 고정 직교 사전의 정확한 단위 진폭 게이트는 필드에 따라 서로 다른 hard 밀도를 만들며 같은 필드에서는 반복마다 같은 결정에 도달한다. 양의 잡음에서 그 밀도는 연속인 입력 임계값을 따라 움직인다. 이는 학습이 성공하면 v1 신호가 반드시 강해진다는 주장을 배제한다. soft-total의 within 항에는 같은 결론을 붙일 수 없다. 반대로 희귀한 whole-fit 실패를 놓칠 확률은 패널 크기를 늘린다고 사라지지 않는다. 반복 법칙에 질량 $\epsilon$의 새 bank 유형을 섞으면, 두 실험은 그 유형이 한 번도 뽑히지 않는 확률 $(1-\epsilon)^R$만큼 같은 관측을 만들 수 있다. [기존 A0 stable-hard 대조](../../../../tex/aps/apssamp.tex#L755)

**일곱 실제 목표점과 정확한 곡선도 참 밀도를 식별하지 못한다.** 다음은 20:43 마스크 반례를 v1의 타깃 허용차와 엄격한 양쪽 조건까지 넓힌 것이다. $K=d=16,\ D=D_\star=I,\ a_j=1,\ b=0$, $X_j=S_j+\sigma Z_j$, $p\in\{1/16,1/8,1/4\}$, $\sigma>0$로 둔다. 첫 여덟 슬롯에 $F_j=\mathbf1[X_{2j-1}>X_{2j}]$, 나머지에는 $F_j=0$을 놓는다. 앞 여덟 값은 독립 공정 비트다. $r=EF=1/4$이며 전체 $F$ 배열 법칙은 $p$와 무관하다. 비교, 항상 켜기·끄기는 유한 아핀 logit으로, 단위 진폭은 softplus 상수로 표현한다. 모든 run의 signed matching은 정확하다. [기존 proxy 반례의 정보 범위](../../vg-sae-theory-audit-20261201/IDENTIFICATION_PROOFS_KO.md) · [실제 target, tolerance, threshold](../../../../src/phase2_density.py#L12)

- 아래쪽에서 여덟 proxy 슬롯 중 $l=1,5,7$개를 균등히 골라 $F_j$를 쓰고 다른 슬롯을 끈다. $c=l/8,\ \pi=cF$이며 각 run의 모집단 밀도는 $l/32$다.
- 위쪽에서 proxy 슬롯 $n_v$개와 나머지 슬롯 $n_0$개를 항상 켜고 다른 슬롯에는 $F_j$를 유지한다. $w=n_v+2n_0$를 고정하고, $E n_v=E n_0=w/3$이 되게 정수쌍을 섞고 각 부류 내에서는 균등 선택한다. $w=3,8,14,19$에서 각각 $n_v=1,\ \{2,4\},\ \{4,6\},\ \{5,7\}$로 가능하다. $n_0=(w-n_v)/2$는 항상 허용된 정수이고 $w/3$은 각 구간 안에 있다. 모든 슬롯의 강제 활성확률은 $c=w/24$다. 따라서 $\pi=F+c(1-F)$이고 각 run의 밀도는 $(8+w)/32$다.

아래 세 밀도 $1/32,5/32,7/32$는 v1의 $.03,.15,.225$, 위 네 밀도 $11/32,16/32,22/32,27/32$는 $.3375,.50625,.675,.85$의 허용차 **안쪽**이다. 각 목표에는 같은 밀도의 reference를 둔다. 추가 명목 controls는 같은 함수를 중복해도 된다. 아래에서 $U=r c(1-c)$, 위에서 $U=(1-r)c(1-c)$이므로 일곱 점의 모집단 곡선은 $f(\rho;1/4)$에 정확히 놓인다. 적합 가능한 격자에서 $1/4$는 안쪽 후보이고 위 분리식으로 모집단 최소 SSE는 그 점에서 유일하다. 유한 align·select 패널에서도 각 proxy 슬롯의 표본 1 비율이 정확히 $1/2$인 사건은 양의 확률을 가진다. v1 패널 크기는 짝수이므로 그 사건에서 모든 모형의 native 밀도는 표의 분수와 같고 drift는 0이다. 이 논증은 유한 $R$의 $\hat U$가 정확히 포물선을 따르거나 전체 shape·bootstrap gate를 넘는다는 주장을 쓰지 않는다.

같은 설계를 세 세계에 적용하면 align/select/reference를 포함한 **전체 hard mask 실험**이 같은 법칙을 가진다. 학습하지 않아도 표현 가능한 bank의 반례다. 원시 입력, 실제 최적화 경로, 계수 또는 재구성 잔차까지 주는 절차의 법칙은 이 증명으로 같아지지 않는다. 공통 보고 사건에서 $Lq$의 세 상대오차 20% 구간은 서로소다. 따라서 어떤 mask-only 규칙의 세계별 ‘보고하고 20% 이내’ 확률을 합해도 공통 보고 확률을 넘지 못한다. 일곱 점과 정확한 모집단 shape를 증명에 추가했으므로 coverage만 고쳐서는 구조 가정을 대신할 수 없다. [Soh의 고정 변수 선택 가정](https://arxiv.org/html/2509.06383v1) · [Link의 이질적 검출에 관한 선행 한계](https://doi.org/10.1111/j.0006-341X.2003.00129.x)

참 교사에 가까운 proxy도 작은 편향을 만든다. 직교 단위 진폭의 같은 생성모형에서 모든 $F_j=\mathbf1[X_j>1/2]$로 바꾸면 $r-p=(1-2p)\Phi[-1/(2\sigma)]$다. 오탐·미탐 모두 양수이며 $\sigma\downarrow0$에서 작아진다. 모든 슬롯의 proxy 발화율이 같으므로 균등하게 뽑은 고정 개수의 슬롯만 proxy를 쓰거나 항상 켜는 방식은 각 run의 밀도를 맞추고 $f(\rho;r)$를 정확히 만든다. 이 구성의 관측 격자는 앞의 일곱 점 반례와 다르다. 부류 내 이질성은 $V\le\Pr(F\ne T)$다. 같은 thinning/filling을 $T$에 적용한 값을 부류 평균 대신 대입한 제곱오차가 이 상한 이하이기 때문이다. 참 밀도의 각 가지에서 반대 방향 오류 질량도 $\Pr(F\ne T)+|r-p|$ 이하이다. 두 접점 사이에서만 가지가 바뀌며, 그 구간의 추가 선택 또는 제거 질량은 $|r-p|$ 이하다. 작은 구조 오차는 정량적 근접성의 근거가 되지만 잘못된 접점이 정확히 사라지지는 않는다.

## 4. C2b 정리 후보: 배포 정책의 복원 이득

한 세계의 완성된 bank와 선택 결과를 고정한다. $D_{\rm dep}\in\{0,1\}$는 추정값이 있고 모든 반복에 허용차 내 실제 체크포인트가 있는 사건이다. $P$는 $D_{\rm dep}=1$이면 $\hat q$ 최근접 후보 $Q$, 그 외에는 select hard-MSE 정책 $M$을 사용한다. $\ell_{rc}$를 양의 참 대응과 norm-folded hard 계수를 사용한 후보 $c$의 모집단 NMSE라 두고, $L_Q,L_M$은 각 정책이 고른 $\ell_{rc}$의 반복 평균으로 둔다. 동일 bank의 모집단 oracle은 $L_o=R^{-1}\sum_r\min_c\ell_{rc}$다. 그러면
$$
\begin{split}
 \operatorname{Reg}_P&=(1-D_{\rm dep})\operatorname{Reg}_M+
                         D_{\rm dep}\operatorname{Reg}_Q,\\
 L_M-L_P&=D_{\rm dep}(\operatorname{Reg}_M-\operatorname{Reg}_Q).
\end{split}
$$
$Q$가 정의되지 않은 세계의 곱은 0으로 읽는다. 전체 세계의 평균 이득은 배포율을 곱한 배포 시 평균 이득이다. 특히 $E[D_{\rm dep}\operatorname{Reg}_M]$은 얻을 수 있는 평균 이득의 상한이다. 보고 후 배포하지 못한 세계도 이 식에서 fallback이다. $c_{\rm dec}$ 정책을 기준으로는 fallback에서조차 두 정책이 같다는 전제가 없으므로 같은 소거를 적용할 수 없다. [A6 및 P2-B의 정책·비교 기준](../../../EXPERIMENT_PLAN.md)

**충분조건을 계수 오차로 쓴다.** 단위 진폭 교사에서, 한 후보의 native $H$에 붙인 유효 진폭을 $a\ge0$라 하자. 동일한 참 슬롯 대응을 쓸 때
$$
 \ell=\frac{e_-+E[(1-T)Ha^2]+E[TH(a-1)^2]}{q^\star},
 \qquad e_-=E[T(1-H)],\quad e_+=E[(1-T)H].
$$
분모는 슬롯당 생성 에너지 $q^\star$다. $e_++e_-=|\rho-q^\star|+2\min(e_+,e_-)$다. 배포 후보에 $|\rho-q^\star|\le h$, $\min(e_+,e_-)\le\zeta$, $a\le A_{\max}$, $E[TH(a-1)^2]\le\xi$가 독립적으로 성립하면
$$
 \operatorname{Reg}_Q\le L_Q\le
 C_Q=\frac{\max(1,A_{\max}^2)(h+2\zeta)+\xi}{q^\star}.
$$
전역 진폭 상한이 없는 네이티브 모델에서는 동일한 논증에 오탐 진폭 제곱의 직접 상한을 쓰면 된다. 이 식의 $\zeta,\xi$는 실제 **선택 후보**의 조건이며, 프로파일 target에서 평균 낸 $e,V$나 shape 통과로 대체할 수 없다. 한 후보에서 $\hat q$의 align 밀도 오차와 배포 tolerance, align-to-population 오차를 합하면 $h$를 얻는다. 마지막 오차는 사전에 완성된 유한 후보군에 대한 동시 경계 또는 선택과 독립인 평가 패널이 필요하다. adaptive align 패널에서 새 후보를 골랐다면 고정 후보용 경계를 그대로 적용할 수 없다. 배포가 사용하는 $\hat q$ 최근접 후보는 curve에 남은 target과 다를 수 있으므로 A5 drift 통과를 자동 상속하지 않는다. 같은 $H,D$에서 양의 상수 진폭을 키우면 C2a의 입력은 그대로인 채 양의 firing 질량의 NMSE를 임의로 키울 수 있다. [네이티브 hard inference](../../../../src/sae_model.py#L308) · [현행 deployment 규칙](../../../EXPERIMENT_PLAN.md)

따라서 $E[D_{\rm dep}(\operatorname{Reg}_M-C_Q)]$가 양수면 모집단 선택 이득의 충분조건이다. 예를 들어 배포 세계마다 간격이 $g_0>0$ 이상이면 평균 이득은 $g_0\Pr(D_{\rm dep}=1)$ 이상이다. 적은 배포율, 이미 oracle에 가까운 MSE 기준선, amplitude/geometry 오류 중 어느 것이 발목을 잡는지 이 식으로 구분할 수 있다. 테스트에서는 같은 고정 bank·같은 test 행으로 두 정책 차이를 짝지어 기록한다. 공통 경험적 생성 에너지 분모가 양수일 때 위 차이 항등식은 test oracle을 써도 그대로다. 이 oracle은 test에서 최소를 골랐으므로 test regret는 유한 bank의 기술 통계로 함께 보고한다. 모집단 oracle로 읽으려면 후보별 분자와 공통 양의 분모의 동시 오차가 필요하다. 판정 단위는 세계이며 각 세계의 반복을 먼저 평균한다. 원래 C2b 규칙인 평균 NMSE 개선 .02, paired 구간 상한 $<0$, $c_{\rm dec}$ 대비 비열등 guard를 유지한다. 양의 이론 경계가 그 크기를 보이거나 기존 실험에서 충족됐다는 주장은 열려 있다. [P2-B의 endpoints와 판정 기준](../../../EXPERIMENT_PLAN.md)

## 5. 원래 연구에서 어떤 결과를 가져올 것인가

| 연구 분기 | 원고에 남길 근거와 적용 범위 |
|---|---|
| 회귀 VG 및 9월 개발 | 전 데이터가 공유하는 global selector의 재현에서 출발했다. 이후 목적은 per-input VG-SAE의 개발이다. 작은 계산에서 계수·support 개선 신호가 있었으나 보정·정규화·checkpoint 기회에 의존한다. learned prior/초기 precision의 개선은 일관되지 않았고, 순차 복원 보정은 비용을 넘겼다. 같은 학습 세계와 재사용 calibration의 탐색 결과를 새 confirmed seed로 합치지 않는다. [원래 동기](../../../../RESEARCH_BRIEF.md) · [초기 구현과 대조](../../../../REPRODUCTION_NOTES.md#sparse-but-wrong-anchored-pilots-2026-09-22) |
| Phase 1 | 3세계에서 exact 135 cells, frozen 9 fits, joint 54 fits. 직교 조건의 best-found MF 오차는 사실상 0이며 아핀 gate witness가 있다. frozen encoder의 잔여 KL에는 최적화 오차가 들어간다. 겹침 .95에서는 MF refinement가 reverse KL을 내리면서 모든 세계에서 Brier·marginal NLL·marginal MSE가 악화했다. Brier/NLL은 확률 정확도이며 순수 calibration 지표가 아니다. 11,752건 local 반응은 같은 자료의 내부·정상성·양의 Hessian 조건에서의 재분석이다. variance 삭제의 양면 효과는 profiled precision 반응을 포함한다. L1 grid count가 맞지 않아 그 표로 matched-count 우위를 주장할 수 없다. [Phase 1 원본 결과](../../vg-sae-first-principles-20260924/EXPERIMENT_RESULTS.md) · [원고 결과와 제외 기준](../../../../tex/aps/apssamp.tex#L554) |
| A0 및 W1 | 동일한 선택률을 준 unequal-frequency·variable-count의 성공은 실제 propensity 이질성 검사가 아니다. 별도 이질성·복제 구성은 잘못된 구조에서도 shape-valid가 가능함을 보였다. 두 개발 세계의 350 fits/1,050 snapshots, 96개 분석 모두 공통 0–3점이다. 평균·변동·비대칭 여부를 충분한 grid에서 검정한 자료가 없으며, 2k/4k/8k 중 반복 abstention은 추정값 horizon 안정성으로 해석할 수 없다. [A0와 bridge 원자료 요약](../../vg-sae-cloud-20260930/INFERENCE_AUDIT.md) · [사전 계획](../../vg-sae-cloud-20260930/EXPERIMENT_PLAN.prespecified.md) · [실행 manifest](../../vg-sae-cloud-20260930/RUN_MANIFEST.json) |
| W1 이후 개발 수리 | 별도 21-fit/9-fit probe와 fresh precision reset에서 오류 0/3 복원, exact gate-only 및 frozen sign-only 검사는 해당 상태를 수리하지 못했다. Common-field soft curves는 native density-matched hard와 다른 추정 대상이며 24개 모두 보류했다. G1은 공급된 직교·단위 진폭 구조 아래 $D,q,\sigma^2$를 **학습**했다. original detailed protocol이 이관 안내의 known-D 요약보다 우선한다. 두 재사용 세계의 4개 likelihood-selected groups에서 select support가 회복됐으나 32개 수렴 start 중 8개는 오답이다. G2의 네 256-step paths는 mask 결정을 그대로 유지했고 두 warm 목적값은 악화했다. [완료조건과 원본 위치](../../vg-sae-colab-continuation-20261003/RESEARCH_STATE_AUDIT.md) · [G1 freeze 계약](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-generative-20261002/PROTOCOL.md) · [G2 원본 source seal](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-native-retention-20261002/FINAL_SOURCE_HASHES.json) |
| 정규화된 생성 대조의 실패 기전 | 고정 알려진 두 원자, 단위 진폭, $d\ge2$, 모집단 전역 곱근사와 공동 스칼라 분산에서 $\sigma\downarrow0,\ \|d_1+d_2\|/\sigma\to\lambda$를 고정한다. 활동 구간이 $[q_0(1-q_0),q_0]$을 포함하면 모든 고정 $0<\lambda<\infty$에서 활동의 strict bracket이 성립하고 해당 경로의 충분히 작은 prelimit 잡음에 이전된다. $\lambda=0$에서는 아래 끝과 분산비 1이다. $00,11$처럼 **개수가 다른** support가 혼동되는 것이 중요하다. 별도 finite-noise 경계는 양의 crossover 10/16을 인증했고 $\sigma=.05$에서는 미해결이었다. 20/20 terminal 검증은 남은 연결성분별 이미지 폭과 seal을 확인했으며 전체 합집합이나 최적점 유일성은 별개다. [정리의 규범적 증명 §1, §6–9와 source ledger](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-generative-reassessment-20261002/joint_global_sign_proof_20261002/PROOF_PACKAGE.md) · [finite-noise 및 terminal 이력](../../vg-sae-colab-continuation-20261003/CONTINUATION_REPORT_KO.md) · [Turner–Sahani의 vEM 모수 편향](https://www.cambridge.org/core/books/abs/bayesian-time-series-models/two-problems-with-variational-expectation-maximisation-for-time-series-models/31D8D42F70970751C86FEC41E0E7E8D3) |
| native finite-$\beta$, clean-risk와 기하 | 무잡음 finite-bias 사례는 10/16에서 감소를 수치 구분했고 사전은 고정이었다. 한정된 noisy all-good-clean-risk 집합과의 분리는 6/12 overprecision 조건에서 인증됐다. matched $\beta=400$ 집합 전체 분리는 열려 있고 10월 13일에는 두 유한 모델 쌍만 인증했다. 맞춘 정밀도에서 smooth 평균복원 $f_\theta$의 Stein 항이 들어가므로 $G=C/(2\sigma^2)+J-E\,\mathrm{div}f_\theta+d/2$다. 관측 위험을 clean stochastic 위험 $C$로 옮길 때 이 항을 지울 수 없다. hard 함수에 같은 식을 쓰려면 경계항을 다뤄야 한다. Local-flip/위험→계수 결과에는 bias·기하·위험의 조건이 있고, 전계수 최소 특잇값 하한은 $d<L$에서 불가능하다. [native noise protocol](../../vg-sae-colab-continuation-20261003/NATIVE_NOISE_OBSTRUCTION_PROTOCOL.md) · [matched source freeze](../../vg-sae-colab-continuation-20261013/MATCHED_SOURCE_FREEZE_v1.json) · [clean-risk bridge](../../vg-sae-colab-continuation-20261013/NEXT_RESEARCH_PLAN.md) · [Stein 정리 1](https://doi.org/10.1214/aos/1176345632) |
| 별도 정보 대조와 표본 예산 | Certified projection의 유효 이미지, collapsed Fisher의 국소 폭, conditional-score 256조합의 검증은 공급정보나 목표가 다르다. 후자는 128행 재사용 및 truncated64 대비 우위 미입증으로 닫았다. Arbitrarily weak amplitude에서는 입력 전체를 보아도 uniform finite-sample 보장이 어려우며, 단위 진폭 v1의 관측 실패 원인으로 읽지 않는다. 범용 SURE/MOM과 독립 세쌍 전체 텐서의 반경 한계는 그 공식의 한계다. 앞선 감사의 짝차분과 고정된 직교·원점·잡음 조건의 사전/계수 양성 결과는 양립한다. 그 판독기의 절대 NMSE 보장과 v1 정책의 상대 NMSE 개선은 서로 다른 목표다. [정리와 정보 수준](../../vg-sae-theory-audit-20261201/THEORY_REVIEW_KO.md) · [특정 위험 상한의 예산 한계](../../vg-sae-cross-model-continuation-20261013/FINITE_SAMPLE_BUDGET_OBSTRUCTION.md) |
| 확대 범위 | SynthSAEBench의 오래된 one-seed/200M calibration, EV와 expected-vs-hard readout은 외삽에 부족하다. $K_{\rm true}\ne K_{\rm SAE}$에서는 생성 count와 유일한 좋은 SAE count의 등식을 쓸 수 없다. GPT-2 경로와 Gemma/Llama 계획은 실제 activation에서 참 밀도나 semantic recovery를 검증했다는 증거가 아니다. 원래 core의 BR5는 measurement unresolved, W2 gated, C2a/C2b unentered다. [Stage 2 범위](../../../../REPRODUCTION_NOTES.md) · [Stage 3 계획](../../../../docs/stage3_real_activations.md) · [상태 추적](../../../EXPERIMENT_TRACKER.md) |

## 6. 1차 문헌과 정보가 같은 대조

공개 웹에서 각 분야 원문을 별도로 열어 식과 가정을 대조했다. 현재 참고문헌에서 아래 선행관계가 빠지면 novelty 서술이 너무 넓어진다.

- **물리학.** Tubiana–Monasson의 PRL 출판본 식 (1), (2), 그림 3–4는 희석된 quenched 가중치를 갖는 random RBM, 낮은 온도와 작은 연결 밀도에서 강하게 활성화된 hidden unit 수를 다룬다. $L\sim l/p$의 $p$는 연결 희소성이다. Hou–Huang의 저자본 v2 식 (1)–(2), (5)–(6)은 binary RF weights의 teacher–student overlap과 matched posterior에서의 nuisance 추론을 다룬다. RF 상관 모수 $q$를 SAE의 per-input density로 읽을 수 없다. VG의 올바른 모형 안에서는 교사 posterior의 반복 표본과 참 support의 조건부 교환가능성을 쓸 수 있으나 seed 반복에 그 성질이 생기지는 않는다. Klindt 등의 출판 정보와 공개 v1 §4–5.3은 선형 표현과 sparse recovery, 해석 평가를 구분하는 근거다. 세부 가정은 공개 저자본을 인용하며 출판본 전문과의 동일성은 확인하지 않았다. [Tubiana–Monasson 출판본](https://jertubiana.github.io/files/Tubiana%20and%20Monasson%20-%202017%20-%20Emergence%20of%20Compositional%20Representations%20in%20Rest.pdf) · [Hou–Huang v2](https://arxiv.org/html/1911.02344v2) · [Klindt 등 출판 기록](https://www.nature.com/articles/s42256-026-01259-z) · [공개 저자본 v1](https://arxiv.org/pdf/2503.01824v1)
- **곡선과 반복.** Soh 식 (18)–(19), App. A–B 식 (22)–(25)는 고정 회귀 변수의 data-realization 평균 soft mask와 전체 곡선이다. 정규화 NNLS 가중치에는 생성 likelihood나 interval calibration이 주어지지 않는다. 더 가까운 수학 선례는 Liu–Roeder–Wasserman의 StARS §3.2–4다. $2\theta(1-\theta)$를 두 표본의 edge 불일치로 해석하고, 끝점의 가짜 안정성을 피해 경로를 단조화한다. 그 목적은 subsampling에서 그래프를 선택하는 것이며 VG의 두 가지 kink나 생성 count를 계산하지 않는다. Meinshausen–Bühlmann 정리 1과 Shah–Samworth §2, 정리 1은 선택율에 대한 별도 가정이나 저선택확률 집합을 사용한다. 이들 보장을 학습한 슬롯의 truth alignment 및 density CI로 가져오지 않는다. v1 같은 bank에 기존 raw-min/Vpost 비교를 남기고, 추후 비교를 추가한다면 같은 정보의 StARS형 단순 안정성 규칙을 별도 고정할 가치가 있다. [Soh v1](https://arxiv.org/html/2509.06383v1) · [StARS 원 논문](https://proceedings.neurips.cc/paper_files/paper/2010/file/301ad0e3bd5cb1627a2044908a42fdc2-Paper.pdf) · [Stability Selection](https://rss.onlinelibrary.wiley.com/doi/full/10.1111/j.1467-9868.2010.00740.x) · [Complementary Pairs](https://arxiv.org/pdf/1105.5578)
- **SAE의 density와 seed.** Chanin–Garriga-Alonso v4 §3.6–4, App. E/G는 잘못된 $L_0$의 feature mixing과 $c_{\rm dec}$를 직접 선점한다. 장난감의 최소점과 LM의 probing elbow는 다른 관찰이다. 현재 v1의 내부 구간 $c_{\rm dec}$ 최소 기준선은 LM elbow의 정확한 복제가 아니다. Paulo–Belrose §3의 동일 자료 다른 seed, Gerasimov 등의 §3.2–4 및 §6의 decoder 재등장과 subspace, Nelson 등의 정리 3.6의 근사 isometry·충분한 데이터와 supports, Gadgil 등의 §4 ensemble 구성도 인용한다. 일반적인 cross-seed variability, Hungarian 대응, dictionary ensemble 자체의 신규성을 주장할 수 없다. 본 원고의 기여 후보는 **native density로 맞춘 뒤, 한 입력에서 같은 슬롯이 발화하는지 측정하고, 그 곡선의 생성밀도 전이와 별도 복원 선택을 검증**하는 것이다. [Sparse but Wrong v4](https://arxiv.org/html/2508.16560v4) · [ICML 기록](https://proceedings.mlr.press/v306/chanin26a.html) · [Paulo–Belrose](https://arxiv.org/html/2501.16615) · [Gerasimov 등](https://arxiv.org/html/2606.12138v1) · [Nelson 등](https://arxiv.org/pdf/2605.31245) · [Gadgil 등](https://arxiv.org/html/2505.16077v1)
- **변분 SAE와 생성 희소 모형.** Hinton–Zemel §2의 확률 코드와 자유에너지, Fallah–Rozell §3.2의 thresholded posterior, Velychko 등 정리 1의 정규화된 ELBO stationary entropy, Lu 등 VAEase 정리 4.5의 $\gamma\to0$ 전역 manifold 차원 결과는 각각 선행이다. 마지막 정리에는 다양체 모형과 총 차원 조건이 있으며 binary generating count의 finite-$\beta$ 복원 정리는 아니다. Henniges §2 식 (1)–(2), (8) 및 Drefs의 BSC 모형은 정규화된 prior·잡음·활동 학습을 이미 사용한다. Quirke 등의 binary SAE와 Lee–Soh–Jo의 sparse inverse VG도 비교한다. Stochastic sparsification, 관측별 soft gate, 제곱위험에서의 Bernoulli/독립 noise 분산 보정도 독립 개념으로 새롭지 않다. [Hinton–Zemel](https://papers.neurips.cc/paper_files/paper/1993/file/9e3cfc48eccf81a0d57663e129aef3cb-Paper.pdf) · [Fallah–Rozell](https://proceedings.mlr.press/v162/fallah22a/fallah22a.pdf) · [Velychko 등](https://proceedings.mlr.press/v238/velychko24a/velychko24a.pdf) · [Lu 등](https://arxiv.org/html/2506.04859v1) · [BSC](https://doi.org/10.1007/978-3-642-15995-4_56) · [Drefs 등](https://jmlr.org/papers/volume23/20-233/20-233.pdf) · [Quirke 등](https://arxiv.org/html/2509.25596v1) · [Lee–Soh–Jo](https://arxiv.org/html/2603.12562v1) · [Louizos 등 식 (8)–(12)](https://arxiv.org/pdf/1712.01312) · [Wager 등 §4](https://arxiv.org/pdf/1307.1493)

같은 VG bank에서는 hard-MSE, $c_{\rm dec}$, raw $U$ minimum, within-posterior peak, uniform control을 같은 후보·split·예산에 비교한다. Oracle·참 정렬·soft Bayes support는 evaluator의 진단이다. Small RI-L1은 main 진입 시 같은 재학습 기회와 native count 정의로 수행하는 사전 비교다. TopK가 일곱 점을 구조적으로 만들지 못하면 그대로 보고하고 이를 VG의 density 우위로 세지 않는다. 입력 기반 방법까지 논의할 때는 관측 정보의 층을 공개한다. 예컨대 독립 homogeneous 단위 열과 알려진 noise에서 $\mathrm{tr}\operatorname{Cov}(X)=Lq(1-q)+d\sigma^2$는 과완비에도 성립한다. 알려진 원점이나 잡음으로 얻는 moment/BSC 결과에는 같은 특권을 모든 비교법에 주거나 privileged control로 표기한다. G1의 unknown-noise 설정과도 구분한다. 핵심 v1 방법은 이 대조들로 바꾸지 않는다. [A6, P2-C, W4](../../../EXPERIMENT_PLAN.md) · [정규화된 대조의 실제 정보 계약](../../../../research-import-20261002T131813Z/project/refine-logs/runs/vg-sae-generative-20261002/PROTOCOL.md)

## 7. 원고에 넣을 위치와 판정 기준

- **서론·방법.** 제목은 현재의 연구 질문을 살리되 Abstract는 v1의 coverage 실패와 미측정 C2를 유지한다. §3 interaction 뒤에 $p_c$의 범위, 공통/고정/미니배치 precision, noisy 위험과 hard 위험의 구절을 둔다. 표준 수식과 알려진 변분 항등식은 배경으로 쓰고, 그 항들을 네이티브 SAE에서 섞을 때 관찰되는 차이를 C1으로 둔다. 가까운 두 원자의 normalized bracket과 고정 $\beta$ amplitude 비교는 별개 대조로 간단히 넣고 증명은 부록에 둔다. “negative variational log posterior”라는 코드 docstring보다 실제 conditional surrogate 해석을 따른다. [현재 §3](../../../../tex/aps/apssamp.tex#L203) · [모형 docstring과 실제 분기](../../../../src/sae_model.py#L223)
- **밀도 섹션.** §4의 template 옆에 두 오류·이질성 식, profile 옆에 curvature separation을 둔다. 부록에 조건부 whole-fit 경계와 실제 일곱 점 반례, 양의 잡음 한계, profile plug-in bias를 싣는다. 가정의 검증에는 evaluator가 미리 고정한 $e_\pm,V,d_{\rm al}$ 표와 $\eta_t$를 쓴다. $V$는 고정 패널의 각 truth 부류에서 서로 다른 반복 쌍의 $E_{B,j}(H_rH_s\mid T)-E_{B,j}(H_r\mid T)E_{B,j}(H_s\mid T)$를 평균하고 부류 질량으로 가중하면 조건부 불편 추정이 된다. 같은 반복 내 평균을 제곱하지 않는다. 이 계산은 비어 있지 않은 부류의 고정 패널 검증이며 모집단 보장에는 독립 행 오차가 남는다. $\eta_t$의 부적합, 부호·일대일 정렬의 실패, 작은 $A_\star$ 또는 작은 triplet 간격 중 어느 조건이 깨졌는지 보고한다. 작은 SSE가 오탐·미탐 대조를 대체하지 못한다. [현행 §4–5](../../../../tex/aps/apssamp.tex#L441)
- **개발과 확증.** 출력 상태는 coverage 실패, 구조 오차/프로파일 분리 실패, fit 불완료, estimate abstention, 배포 부재를 혼동하지 않게 기록한다. 정해진 bank의 넓은 field 범위와 중간 해상도는 별개 가설이다. 양쪽 세 점을 실제로 얻어도 정확한 correspondence와 $\eta_t$는 독립 확인이 필요하다. 현재 버전은 두 개발 세계에서 그 첫 조건이 충족되지 않았다. 미래에 native 후보 bank를 개정한다면 label-free grid와 비용·horizon을 별도 동결하고 사용한 개발 세계를 새 세계로 부르지 않는다. R만 늘리는 대책은 §3의 정확한 coverage 식으로 점검할 수 있다. Bridge 코드는 개발 A5 1–4에 한정되고 confirmatory bootstrap/deployment를 구현했다는 근거가 없다. 원고 부록의 horizon 변화 기준에 있는 $>$는 실행 코드의 $\ge$ 경계와 맞춘다. 과거 sweep의 “paper-style” 및 일부 $\ge$ hard threshold를 현재 native $>$ 마스크의 관측으로 대체하지 않는다. [개발 코드](../../../../src/phase2_density.py#L92) · [horizon 판정](../../../../scripts/analyze_phase2_bridge.py#L294) · [과거 지표](../../../../src/sae_sweep_eval.py#L343) · [appendix](../../../../tex/aps/apssamp.tex#L943)
- **가설과 판단.** C2a는 정해진 교사/폭/잡음에서 예상 개수의 정확도와 보고율이다. 전체 보고율 80%, 보고한 상대오차 중앙값 20% 이하, 전체 성공률 70%, cell당 최소 4/6 보고 기준을 그대로 해석한다. 참 밀도에서 양쪽이 유효하고 $\eta_t$ 및 추정 오차가 분리 경계에 충분히 작아야 이 가설의 기전이 지지된다. C2b는 별개의 all-world fallback 정책의 paired utility다. C2a가 성공해도 $E[D_{\rm dep}\operatorname{Reg}_M]$이 작거나 실제 후보의 진폭 오차가 크면 C2b는 기대할 수 없다. 반대로 잘못된 밀도라도 더 나은 operating point를 고르면 C2b만 지지될 수 있다. 두 주장을 강하게 쓰려면 원래 P2-B의 untouched 평가와 같은 bank 기준선이 필요하다. 현재 자료로는 PRE/PRX Intelligence 방향에서는 유한 조건부 물리와 측정 전이의 이론 논문으로, ML 방향에서는 falsifiable selector와 제한 증거를 제시하는 연구로 구성할 수 있다. 검증된 density method나 우위 논문으로 제시하는 것은 보류한다. [원래 원고의 결과별 서사](../../../../PAPER_PLAN.md) · [P2-B](../../../EXPERIMENT_PLAN.md)

새로 제안한 결과의 범위는 branch별 정확한 오차 항등식, 프로파일의 정량 분리, 유한 repeat/panel의 동시 경계, all-run coverage의 반복 수 역효과, v1 일곱 목표점을 덮는 동일 마스크 법칙, 조건부 정책 이득이다. 새 proof에 선행하는 일반 원리는 위 출처에 귀속했다. 특정 native optimizer에서 정렬, 구조 오차, 유한 표본 반경, 배포 bank의 risk margin이 충분하다는 근거는 열려 있다. 증명과 출처를 대조한 1차 의견이며, 수치 분석이나 실험 결과를 새로 추가하지 않았다.
