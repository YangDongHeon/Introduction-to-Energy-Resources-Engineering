import numpy as np
import matplotlib.pyplot as plt

# 1. 입력 물성 및 지압 조건 설정
# ---------------------------------------------------------
r_tunnel = 1.0          # 터널 반경 (m, 정규화 가능)
Sv = 7.5                # 수직 응력 (MPa)
K0 = 0.3                # 측압 계수
Sh = Sv * K0            # 수평 응력 (MPa) -> 2.25 MPa

UCS = 75.0              # 일축압축강도 (MPa)
sigma_ci = 25.0         # 균열 개시 응력 (MPa, UCS의 33%)
tensile_str = 0.0       # 인장 강도 (일반적으로 암석은 0에 가까움, 필요시 수정)

# 2. Kirsch 해 (무지보 원형 공동 응력장 이론해) 함수 정의
# ---------------------------------------------------------
def kirsch_solution(r, theta, a, sv, sh):
    """
    r: 중심으로부터의 거리
    theta: 수평축 기준 반시계 방향 각도 (라디안)
    a: 터널 반경
    sv: 수직 응력 (Far-field Vertical Stress)
    sh: 수평 응력 (Far-field Horizontal Stress)
    """
    # 응력 변환을 위해 평균 응력과 편차 응력 성분 사용
    # 수식은 일반적인 Kirsch 해의 중첩 원리를 따름
    
    # 항 계산 편의를 위한 변수
    ra2 = (a / r) ** 2
    ra4 = (a / r) ** 4
    p_avg = (sv + sh) / 2
    p_dev = (sv - sh) / 2

    # Kirsch 방정식 구현 (압축 +, 인장 - 기준)
    # Sigma_r (반경 방향 응력)
    sig_r = p_avg * (1 - ra2) - p_dev * (1 - 4*ra2 + 3*ra4) * np.cos(2*theta)
    
    # Sigma_theta (접선 방향 응력) - 가장 중요 (파괴 판단 기준)
    sig_theta = p_avg * (1 + ra2) + p_dev * (1 + 3*ra4) * np.cos(2*theta)
    
    # Tau_rtheta (전단 응력)
    tau_rt = -p_dev * (1 + 2*ra2 - 3*ra4) * np.sin(2*theta)
    
    return sig_r, sig_theta, tau_rt

# 3. 계산 영역 설정 (메쉬 생성과 유사)
# ---------------------------------------------------------
# 터널 벽면(r=a)에서의 응력이 가장 중요하므로 벽면을 따라 계산
theta_deg = np.linspace(0, 360, 361)
theta_rad = np.deg2rad(theta_deg)
r_wall = np.full_like(theta_rad, r_tunnel)

# 벽면 응력 계산
sig_r_wall, sig_theta_wall, tau_wall = kirsch_solution(r_wall, theta_rad, r_tunnel, Sv, Sh)

# 4. 파괴 기준 검토 및 결과 분석
# ---------------------------------------------------------
# 압축 파괴 검토: 접선 응력이 균열 개시 응력(Sigma_CI)보다 큰가?
# 인장 파괴 검토: 접선 응력이 0(또는 인장강도)보다 작은가? (인장이 음수일 경우)
# *주의: 암반공학에서 보통 압축을 양수(+)로 둡니다.

max_comp_stress = np.max(sig_theta_wall)
min_tens_stress = np.min(sig_theta_wall) # 인장 응력 (음수 값 확인)

print(f"--- 해석 결과 요약 ---")
print(f"입력 조건: Sv={Sv} MPa, Sh={Sh} MPa (K={K0})")
print(f"최대 압축 응력 (측벽부): {max_comp_stress:.2f} MPa")
print(f"  -> 균열 개시 응력 ({sigma_ci} MPa) 초과 여부: {'초과 (파괴 위험)' if max_comp_stress > sigma_ci else '이하 (안전)'}")
print(f"최대 인장 응력 (천정부): {min_tens_stress:.2f} MPa")
print(f"  -> 인장 파괴 발생 여부 (0 MPa 미만): {'발생 예상' if min_tens_stress < -tensile_str else '발생 안함'}")

# 5. 시각화 (Polar Plot & Stress Distribution)
# ---------------------------------------------------------
fig = plt.figure(figsize=(12, 6))

# [Subplot 1] 터널 벽면을 따른 접선 응력 분포
ax1 = fig.add_subplot(1, 2, 1)
ax1.plot(theta_deg, sig_theta_wall, label=r'$\sigma_{\theta}$ (Tangential Stress)', color='blue', linewidth=2)
ax1.axhline(y=sigma_ci, color='red', linestyle='--', label=f'Crack Initiation ({sigma_ci} MPa)')
ax1.axhline(y=-tensile_str, color='green', linestyle='--', label='Tensile Limit (0 MPa)')
ax1.fill_between(theta_deg, sig_theta_wall, sigma_ci, where=(sig_theta_wall >= sigma_ci), color='red', alpha=0.3, label='Compressive Failure Zone')
ax1.fill_between(theta_deg, sig_theta_wall, -tensile_str, where=(sig_theta_wall <= -tensile_str), color='green', alpha=0.3, label='Tensile Failure Zone')

# 교차점 계산 및 플롯에 각도 표시
# 압축 파괴 교차점
comp_cross_indices = np.where(np.diff(np.sign(sig_theta_wall - sigma_ci)))[0]
for idx in comp_cross_indices:
    angle = theta_deg[idx]
    ax1.plot(angle, sigma_ci, 'ko')
    ax1.annotate(f'{angle:.0f}°',
                 xy=(angle, sigma_ci),
                 xytext=(angle, sigma_ci - 3), # 텍스트를 점 위로 이동
                 arrowprops=dict(facecolor='black', arrowstyle="->", connectionstyle="arc3,rad=0"),
                 ha='center', va='bottom')

# 인장 파괴 교차점
if min_tens_stress < -tensile_str:
    tens_cross_indices = np.where(np.diff(np.sign(sig_theta_wall - (-tensile_str))))[0]
    for i, idx in enumerate(tens_cross_indices):
        angle = theta_deg[idx]
        ax1.plot(angle, -tensile_str, 'ko')
        # 화살표 길이를 다르게 하여 주석 분리 (짝수/홀수 인덱스)
        vertical_offset = 3 if i % 2 == 0 else 6
        ax1.annotate(f'{angle:.1f}°',
                     xy=(angle, -tensile_str),
                     xytext=(angle, -tensile_str + vertical_offset),
                     arrowprops=dict(facecolor='black', arrowstyle="->", connectionstyle="arc3,rad=0"),
                     ha='center', va='bottom')
        
ax1.set_xlabel('Angle (degree) [0=Right, 90=Top]')
ax1.set_ylabel('Stress (MPa)')
ax1.set_title('Tangential Stress Distribution along Tunnel Wall')
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='upper right')

# [Subplot 2] 터널 주변 응력장 등고선 (Contour Plot)
# 시각화를 위해 격자 생성 (직교 좌표계 변환)
x = np.linspace(-3*r_tunnel, 3*r_tunnel, 100)
y = np.linspace(-3*r_tunnel, 3*r_tunnel, 100)
X, Y = np.meshgrid(x, y)
R_grid = np.sqrt(X**2 + Y**2)
Theta_grid = np.arctan2(Y, X)

# 터널 내부(R < a)는 마스킹 처리
mask = R_grid < r_tunnel
R_grid[mask] = np.nan

# 전체 영역 응력 계산
_, Sig_theta_grid, _ = kirsch_solution(R_grid, Theta_grid, r_tunnel, Sv, Sh)

ax2 = fig.add_subplot(1, 2, 2, aspect='equal')
cp = ax2.contourf(X, Y, Sig_theta_grid, levels=20, cmap='jet')
cbar = plt.colorbar(cp, ax=ax2, label='Tangential Stress (MPa)')

# 터널 형상 그리기
tunnel_circle = plt.Circle((0, 0), r_tunnel, color='white', ec='black')
ax2.add_patch(tunnel_circle)
ax2.set_title('Stress Contour around Tunnel')
ax2.set_xlabel('x (m)')
ax2.set_ylabel('y (m)')

plt.tight_layout()
plt.savefig("Kirsch_equation_results.png", dpi=300)