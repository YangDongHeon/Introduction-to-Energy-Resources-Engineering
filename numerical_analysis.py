import numpy as np
import matplotlib.pyplot as plt
import time
import argparse

# ==========================================
# 0. 명령줄 인자 파싱
# ==========================================
parser = argparse.ArgumentParser(description="2D FEM analysis for a circular or elliptical tunnel.")
parser.add_argument('--shape', type=str, default='circle', choices=['circle', 'ellipse'],
                    help="Shape of the tunnel opening ('circle' or 'ellipse').")
parser.add_argument('--hw_ratio', type=float, default=1.2,
                    help="Height-to-width ratio for the ellipse (e.g., 1.2). Ignored for circle.")
args = parser.parse_args()

# GPU 설정 (CuPy 사용 가능하면 GPU, 아니면 CPU)
use_gpu = False
try:
    import cupy as cp
    xp = cp
    use_gpu = True
    print(f"✅ CuPy 감지: GPU {cp.cuda.runtime.getDeviceCount()}개 사용")
except ImportError:
    xp = np
    print("⚠️ CuPy 없음: CPU(NumPy)로 풀이")


# ==========================================
# 1. 지반 / 재료 / 해석 조건
# ==========================================
Sv = 7.5          # MPa, 수직 주응력 (압축 +)
K0 = 0.3
Sh = Sv * K0      # MPa, 수평 주응력 (압축 +)

E = 50000.0       # MPa
nu = 0.25
plane_strain = True

Rin = 1.0         # 공동 반경 (원:반지름, 타원:수평축 반지름)
Rout = 5.0        # 외곽 반경 (너무 작으면 해석해와 차이 큼)

Nr = 16*2           # 반경 방향 분할 수
Nth = 120*2         # 둘레 방향 분할 수

print(f"Running analysis for shape='{args.shape}' with H/W ratio={args.hw_ratio if args.shape == 'ellipse' else 1.0}")

# ==========================================
# 2. 환형 영역 메쉬 생성 (수정됨)
# ==========================================
def generate_mesh(shape, Rin, Rout, Nr, Nth, hw_ratio=1.0):
    """원형 또는 타원형 환형 영역에 대한 삼각형 메쉬를 생성합니다."""
    thetas = np.linspace(0.0, 2.0 * np.pi, Nth, endpoint=False)

    nodes = []
    if shape == 'circle':
        rs = np.linspace(Rin, Rout, Nr + 1)
        for r in rs:
            for th in thetas:
                x = r * np.cos(th)
                y = r * np.sin(th)
                nodes.append([x, y])
    elif shape == 'ellipse':
        # a: 수평축 반지름, b: 수직축 반지름
        a_vals = np.linspace(Rin, Rout, Nr + 1)
        b_vals = a_vals * hw_ratio
        for a, b in zip(a_vals, b_vals):
            for th in thetas:
                x = a * np.cos(th)
                y = b * np.sin(th)
                nodes.append([x, y])

    nodes = np.array(nodes, dtype=float)

    def nid(i, j):
        return i * Nth + (j % Nth)

    elems = []
    for i in range(Nr):
        for j in range(Nth):
            n00 = nid(i, j)
            n01 = nid(i, j + 1)
            n10 = nid(i + 1, j)
            n11 = nid(i + 1, j + 1)
            elems.append([n00, n10, n11])
            elems.append([n00, n11, n01])

    elems = np.array(elems, dtype=int)
    return nodes, elems


nodes, elems = generate_mesh(args.shape, Rin, Rout, Nr, Nth, args.hw_ratio)
n_nodes = nodes.shape[0]
n_elems = elems.shape[0]
ndof = 2 * n_nodes
print(f"Mesh: {n_nodes} nodes, {n_elems} tris, dof={ndof}")


# ==========================================
# 3. 요소 강성 (선형 삼각형, plane strain/stress) – NumPy
# ==========================================
def element_stiffness(xy, E, nu, plane_strain=True, thickness=1.0):
    x1, y1 = xy[0]
    x2, y2 = xy[1]
    x3, y3 = xy[2]

    A_signed = 0.5 * ((x2 - x1)*(y3 - y1) - (x3 - x1)*(y2 - y1))
    if A_signed <= 0.0:
        x2, y2, x3, y3 = x3, y3, x2, y2
        A_signed = 0.5 * ((x2 - x1)*(y3 - y1) - (x3 - x1)*(y2 - y1))
    A = A_signed

    b1 = y2 - y3
    b2 = y3 - y1
    b3 = y1 - y2
    c1 = x3 - x2
    c2 = x1 - x3
    c3 = x2 - x1

    B = np.array([
        [b1, 0.0, b2, 0.0, b3, 0.0],
        [0.0, c1, 0.0, c2, 0.0, c3],
        [c1, b1, c2, b2, c3, b3]
    ]) / (2.0 * A)

    if plane_strain:
        coef = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        D = coef * np.array([
            [1.0 - nu,     nu,           0.0],
            [    nu, 1.0 - nu,           0.0],
            [   0.0,    0.0, 0.5 * (1.0 - 2.0 * nu)]
        ])
    else:  # plane stress
        coef = E / (1.0 - nu**2)
        D = coef * np.array([
            [1.0,   nu,        0.0],
            [  nu, 1.0,        0.0],
            [0.0,  0.0, 0.5 * (1.0 - nu)]
        ])

    Ke = thickness * A * (B.T @ D @ B)
    return Ke, B, A, D


# ==========================================
# 4. 전역 강성 / 하중 조립 (수정됨)
# ==========================================
def assemble_system(nodes, elems, E, nu, shape, Rin, Rout, Sv, Sh, hw_ratio=1.0, plane_strain=True):
    n_nodes = nodes.shape[0]
    ndof = 2 * n_nodes
    K = np.zeros((ndof, ndof))
    F = np.zeros(ndof)

    for conn in elems:
        xy = nodes[conn]
        Ke, B, A, D = element_stiffness(xy, E, nu, plane_strain)
        dofs = []
        for nid in conn:
            dofs.extend([2 * nid, 2 * nid + 1])
        dofs = np.array(dofs, dtype=int)
        K[np.ix_(dofs, dofs)] += Ke

    # 외곽 경계 노드 찾기
    if shape == 'circle':
        r = np.linalg.norm(nodes, axis=1)
        outer_nodes_mask = np.abs(r - Rout) < 1e-6
    elif shape == 'ellipse':
        a_out, b_out = Rout, Rout * hw_ratio
        outer_nodes_mask = np.abs((nodes[:, 0]**2 / a_out**2) + (nodes[:, 1]**2 / b_out**2) - 1.0) < 1e-6
    
    outer_nodes = np.where(outer_nodes_mask)[0]
    theta_outer = np.arctan2(nodes[outer_nodes, 1], nodes[outer_nodes, 0])
    order = np.argsort(theta_outer)
    outer_nodes = outer_nodes[order]
    m = len(outer_nodes)

    sigma_inf = np.array([[-Sh, 0.0], [0.0, -Sv]])
    thickness = 1.0

    for i in range(m):
        n1 = outer_nodes[i]
        n2 = outer_nodes[(i + 1) % m]
        x1, y1 = nodes[n1]
        x2, y2 = nodes[n2]
        le = np.hypot(x2 - x1, y2 - y1)
        xm, ym = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        # 법선 벡터 계산 (수정)
        if shape == 'circle':
            rm = np.hypot(xm, ym)
            nx, ny = xm / rm, ym / rm
        elif shape == 'ellipse':
            a_out, b_out = Rout, Rout * hw_ratio
            grad_x = 2 * xm / a_out**2
            grad_y = 2 * ym / b_out**2
            norm_grad = np.hypot(grad_x, grad_y)
            nx, ny = grad_x / norm_grad, grad_y / norm_grad
        
        nvec = np.array([nx, ny])
        t = sigma_inf @ nvec
        fe = thickness * le * np.array([t[0] / 2.0, t[1] / 2.0, t[0] / 2.0, t[1] / 2.0])
        
        dofs_f = [2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1]
        F[dofs_f] += fe

    return K, F


K_np, F_np = assemble_system(nodes, elems, E, nu, args.shape, Rin, Rout, Sv, Sh, args.hw_ratio, plane_strain)
print("✅ 전역 행렬 K, F 조립 완료")


# ==========================================
# 5. Dirichlet 경계 (강체 운동 제거용) – NumPy
# ==========================================
def find_node_at_angle(nodes, shape, radius, angle_target, hw_ratio=1.0,
                       tol_r=1e-3, tol_angle=np.deg2rad(5.0)):
    """지정된 각도에 있는 외곽 경계 노드를 찾습니다."""
    if shape == 'circle':
        r = np.linalg.norm(nodes, axis=1)
        outer_mask = (np.abs(r - radius) < tol_r)
    elif shape == 'ellipse':
        a_out, b_out = radius, radius * hw_ratio
        # 타원 방정식 ((x/a)^2 + (y/b)^2 = 1)을 만족하는 노드 찾기
        val = (nodes[:, 0]**2 / a_out**2) + (nodes[:, 1]**2 / b_out**2)
        outer_mask = np.abs(val - 1.0) < tol_r
    else:
        raise ValueError(f"Unknown shape: {shape}")

    theta = np.arctan2(nodes[:, 1], nodes[:, 0])
    diff_angle = np.mod(theta - angle_target + np.pi, 2.0 * np.pi) - np.pi
    
    idx = np.where(outer_mask & (np.abs(diff_angle) < tol_angle))[0]
    
    if len(idx) == 0:
        # 노드를 찾지 못한 경우, 가장 가까운 노드를 대신 반환
        print(f"⚠️ Warning: No node found at angle {np.rad2deg(angle_target):.1f} deg. Finding closest one.")
        outer_nodes_indices = np.where(outer_mask)[0]
        if len(outer_nodes_indices) == 0:
             raise IndexError("Could not find any nodes on the outer boundary.")
        
        angles_on_boundary = np.arctan2(nodes[outer_nodes_indices, 1], nodes[outer_nodes_indices, 0])
        angle_diffs = np.mod(angles_on_boundary - angle_target + np.pi, 2.0 * np.pi) - np.pi
        closest_node_local_idx = np.argmin(np.abs(angle_diffs))
        return np.array([outer_nodes_indices[closest_node_local_idx]])

    return idx

# 경계조건은 외곽 경계의 형상과 무관하게 동일하게 적용 가능
n_fix1 = find_node_at_angle(nodes, args.shape, Rout, 0.0, hw_ratio=args.hw_ratio)[0]
n_fix2 = find_node_at_angle(nodes, args.shape, Rout, 0.5 * np.pi, hw_ratio=args.hw_ratio)[0]

fixed_dofs = [2 * n_fix1, 2 * n_fix1 + 1, 2 * n_fix2 + 1]
fixed_vals = [0.0, 0.0, 0.0]

fixed_dofs = [2 * n_fix1, 2 * n_fix1 + 1, 2 * n_fix2 + 1]
fixed_vals = [0.0, 0.0, 0.0]

def apply_dirichlet(K, F, fixed_dofs, fixed_vals):
    K_mod = K.copy()
    F_mod = F.copy()
    for dof, val in zip(fixed_dofs, fixed_vals):
        K_mod[dof, :] = 0.0
        K_mod[:, dof] = 0.0
        K_mod[dof, dof] = 1.0
        F_mod[dof] = val
    return K_mod, F_mod

K_np_bc, F_np_bc = apply_dirichlet(K_np, F_np, fixed_dofs, fixed_vals)


# ==========================================
# 6. 선형계 풀이: GPU(CuPy) 우선, 없으면 CPU
# ==========================================
print("🔧 선형계 K u = F 풀이 시작...")

t0 = time.time()
if use_gpu:
    K_gpu = cp.asarray(K_np_bc)
    F_gpu = cp.asarray(F_np_bc)
    u_gpu = cp.linalg.solve(K_gpu, F_gpu)
    cp.cuda.Stream.null.synchronize()
    u_np = cp.asnumpy(u_gpu)
else:
    u_np = np.linalg.solve(K_np_bc, F_np_bc)
t1 = time.time()

print(f"✅ 풀이 완료 (경과시간: {t1 - t0:.3f} s, {'GPU' if use_gpu else 'CPU'} 사용)")

u = u_np
ux = u[0::2]
uy = u[1::2]


# ==========================================
# 7. 요소 응력 계산 (tension(+) 기준)
# ==========================================
elem_sigma = []

for conn in elems:
    xy = nodes[conn]
    Ke, B, A, D = element_stiffness(xy, E, nu, plane_strain)
    dofs = []
    for nid in conn:
        dofs.extend([2 * nid, 2 * nid + 1])
    dofs = np.array(dofs, dtype=int)

    u_e = u[dofs]
    eps = B @ u_e
    sigma = D @ eps
    sx, sy, sxy = sigma

    xc = xy[:, 0].mean()
    yc = xy[:, 1].mean()

    elem_sigma.append([xc, yc, sx, sy, sxy])

elem_sigma = np.array(elem_sigma)


# ==========================================
# 8. 결과 후처리: 각도 보정 및 스무딩
# ==========================================
xc = elem_sigma[:, 0]
yc = elem_sigma[:, 1]
thetac = np.arctan2(yc, xc)
thetac = np.where(thetac < 0, thetac + 2 * np.pi, thetac)

sx = elem_sigma[:, 2]
sy = elem_sigma[:, 3]
sxy = elem_sigma[:, 4]

# 내벽 근처 요소 선택 (수정)
if args.shape == 'circle':
    rc = np.hypot(xc, yc)
    dr = (Rout - Rin) / Nr
    inner_mask = rc < (Rin + 0.7 * dr)
elif args.shape == 'ellipse':
    a_in, b_in = Rin, Rin * args.hw_ratio
    inner_mask = (xc**2 / a_in**2 + yc**2 / b_in**2) < 1.2 # 내벽 근처 요소 선택 기준

thetac_i = thetac[inner_mask]
sx_i = sx[inner_mask]
sy_i = sy[inner_mask]
sxy_i = sxy[inner_mask]

# 접선 응력(Hoop Stress) 계산
# 타원의 경우, 각 위치에서의 접선 벡터를 정확히 계산해야 함
if args.shape == 'circle':
    tx_i = -np.sin(thetac_i)
    ty_i =  np.cos(thetac_i)
elif args.shape == 'ellipse':
    a_in, b_in = Rin, Rin * args.hw_ratio
    # 파라미터 각도(theta)에 대한 미분으로 접선 벡터 구하기
    # x' = -a*sin(t), y' = b*cos(t)
    # thetac_i는 위치각이므로 파라미터 각도와 다름. 여기서는 근사적으로 사용
    tx_i = -a_in * np.sin(thetac_i)
    ty_i =  b_in * np.cos(thetac_i)
    norm_t = np.hypot(tx_i, ty_i)
    tx_i /= norm_t
    ty_i /= norm_t

sigma_tt_tension = []
for sx_val, sy_val, sxy_val, tx_val, ty_val in zip(sx_i, sy_i, sxy_i, tx_i, ty_i):
    sigma_mat = np.array([[sx_val,  sxy_val], [sxy_val, sy_val]])
    t_vec = np.array([tx_val, ty_val])
    sigma_tt = float(t_vec @ sigma_mat @ t_vec)
    sigma_tt_tension.append(sigma_tt)

sigma_tt_tension = np.array(sigma_tt_tension)
sigma_tt_comp = -sigma_tt_tension

order = np.argsort(thetac_i)
theta_fem = thetac_i[order]
sigma_fem = sigma_tt_comp[order]

theta_fem = np.append(theta_fem, theta_fem[0] + 2*np.pi)
sigma_fem = np.append(sigma_fem, sigma_fem[0])

def moving_average(data, window_size):
    box = np.ones(window_size) / window_size
    return np.convolve(data, box, mode='same')

sigma_fem_smooth = moving_average(sigma_fem, window_size=8)

# ==========================================
# 9. Kirsch 해 계산 (원형 터널인 경우에만)
# ==========================================
SHOW_KIRSCH = (args.shape == 'circle')
if SHOW_KIRSCH:
    theta_full = np.linspace(0.0, 2.0 * np.pi, 361)
    sigma_kirsch = Sv * ((1.0 + K0) + 2.0 * (1.0 - K0) * np.cos(2.0 * theta_full))
    theta_deg_full = np.degrees(theta_full)

theta_deg_fem = np.degrees(theta_fem)

import matplotlib.tri as mtri

# ==========================================
# 11. 시각화 설정
# ==========================================
LIMIT_TENSION = 0.0
LIMIT_COMPRESSION = 18.0

# ==========================================
# 12. 등고선 데이터 준비
# ==========================================
node_sigma_sum = np.zeros((n_nodes, 3))
node_count = np.zeros(n_nodes)

for i, conn in enumerate(elems):
    s_vals = elem_sigma[i, 2:5]
    for nid in conn:
        node_sigma_sum[nid] += s_vals
        node_count[nid] += 1

node_sigma_avg = node_sigma_sum / node_count[:, None]

x_nodes = nodes[:, 0]
y_nodes = nodes[:, 1]
th_nodes = np.arctan2(y_nodes, x_nodes)

sx_n = node_sigma_avg[:, 0]
sy_n = node_sigma_avg[:, 1]
sxy_n = node_sigma_avg[:, 2]

# 접선 벡터 계산 (수정)
if args.shape == 'circle':
    tx = -np.sin(th_nodes)
    ty =  np.cos(th_nodes)
elif args.shape == 'ellipse':
    # 각 노드의 (a,b) 값을 추정하기 어려우므로, 위치각으로 근사
    a = np.hypot(x_nodes, y_nodes / args.hw_ratio) # 근사적인 a값
    b = a * args.hw_ratio
    tx = -a * np.sin(th_nodes)
    ty =  b * np.cos(th_nodes)
    norm_t = np.hypot(tx, ty)
    tx /= norm_t
    ty /= norm_t

sigma_tt_nodes_tension = (tx**2 * sx_n) + (ty**2 * sy_n) + (2 * tx * ty * sxy_n)
sigma_tt_nodes_comp = -sigma_tt_nodes_tension

# ==========================================
# 13. 그래프 교차점 찾기 함수
# ==========================================
def find_crossing_angles(theta_arr, sigma_arr, threshold):
    crossings = []
    for i in range(len(theta_arr) - 1):
        y1 = sigma_arr[i] - threshold
        y2 = sigma_arr[i+1] - threshold
        if y1 * y2 < 0:
            x1, x2 = theta_arr[i], theta_arr[i+1]
            root = x1 + (x2 - x1) * (-y1) / (y2 - y1)
            crossings.append(root)
    return np.array(crossings)

roots_tension = find_crossing_angles(theta_deg_fem, sigma_fem_smooth, LIMIT_TENSION)
roots_compression = find_crossing_angles(theta_deg_fem, sigma_fem_smooth, LIMIT_COMPRESSION)

# ==========================================
# 14. 시각화 (수정됨)
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# --- [왼쪽] 터널 벽면 응력 분포 ---
ax1 = axes[0]

fem_line, = ax1.plot(theta_deg_fem, sigma_fem_smooth, 'b-', linewidth=3.5,
                     label=r'$\sigma_{\theta}$ (FEM, Smoothed)')

if SHOW_KIRSCH:
    kirsch_line, = ax1.plot(theta_deg_full, sigma_kirsch, color='#C00000', linestyle='--', linewidth=2.5, alpha=0.9,
                            label='Kirsch (Analytic)')

crack_limit_line = ax1.axhline(LIMIT_COMPRESSION, color='r', linestyle='--', alpha=0.8, linewidth=2.0,
                               label=f'Crack Initiation ({LIMIT_COMPRESSION} MPa)')
tensile_limit_line = ax1.axhline(LIMIT_TENSION, color='g', linestyle='--', alpha=0.8, linewidth=2.0,
                                 label=f'Tensile Limit ({LIMIT_TENSION} MPa)')

comp_fill = ax1.fill_between(theta_deg_fem, sigma_fem_smooth, LIMIT_COMPRESSION,
                             where=(sigma_fem_smooth >= LIMIT_COMPRESSION),
                             interpolate=True, color='red', alpha=0.3, label='Comp. Failure Zone')
tensile_fill = ax1.fill_between(theta_deg_fem, sigma_fem_smooth, LIMIT_TENSION,
                                where=(sigma_fem_smooth <= LIMIT_TENSION),
                                interpolate=True, color='green', alpha=0.3, label='Tensile Zone')

for i, angle in enumerate(roots_tension):
    ax1.plot(angle, LIMIT_TENSION, 'go', markersize=7)
    ax1.annotate(f'{angle:.0f}°', xy=(angle, LIMIT_TENSION), xytext=(0, 50),
                 textcoords='offset points', ha='center', fontsize=14,
                 arrowprops=dict(arrowstyle='->', color='g', lw=1.5))

for i, angle in enumerate(roots_compression):
    if i == 0 or i == len(roots_compression) - 1:
        continue
    ax1.plot(angle, LIMIT_COMPRESSION, 'ro', markersize=7)
    ax1.annotate(f'{angle:.0f}°', xy=(angle, LIMIT_COMPRESSION), xytext=(0, -60),
                 textcoords='offset points', ha='center', fontsize=14,
                 arrowprops=dict(arrowstyle='->', color='r', lw=1.5))

ax1.set_xlim(0, 360)
ax1.set_ylim(-1, np.max(sigma_fem_smooth)*1.3)
ax1.set_xlabel('Angle (degree) [0=Right, 90=Top]', fontsize=15)
ax1.set_ylabel('Stress (MPa)', fontsize=15)
ax1.set_title(f'Tangential Stress ({args.shape.capitalize()}, H/W={args.hw_ratio if args.shape=="ellipse" else 1.0})', fontsize=18, pad=10)
ax1.grid(True, linestyle=':', alpha=0.7)
ax1.tick_params(axis='both', which='major', labelsize=13)

handles = [fem_line]
if SHOW_KIRSCH: handles.append(kirsch_line)
handles.extend([crack_limit_line, comp_fill, tensile_limit_line, tensile_fill])
labels = [h.get_label() for h in handles]
ax1.legend(handles, labels, loc='upper right', framealpha=0.95, fontsize=13)

# --- [오른쪽] 응력 등고선 (Contour Plot) ---
ax2 = axes[1]

triang = mtri.Triangulation(nodes[:, 0], nodes[:, 1], elems)
# levels = np.linspace(np.min(sigma_tt_nodes_comp), np.max(sigma_tt_nodes_comp), 21)
# contour = ax2.tricontourf(triang, sigma_tt_nodes_comp, levels=levels, cmap='jet')
levels = np.linspace(LIMIT_TENSION, LIMIT_COMPRESSION, 21)
contour = ax2.tricontourf(triang, sigma_tt_nodes_comp, levels=levels, cmap='jet', extend='both')


# 터널 내부 형상 그리기 (수정)
theta_circ = np.linspace(0, 2*np.pi, 200)
if args.shape == 'circle':
    inner_x, inner_y = Rin*np.cos(theta_circ), Rin*np.sin(theta_circ)
else: # ellipse
    a_in, b_in = Rin, Rin * args.hw_ratio
    inner_x, inner_y = a_in*np.cos(theta_circ), b_in*np.sin(theta_circ)

ax2.fill(inner_x, inner_y, color='white', zorder=10)
ax2.plot(inner_x, inner_y, 'k-', linewidth=2.0, zorder=11)

cbar = plt.colorbar(contour, ax=ax2, fraction=0.046, pad=0.04)
cbar.set_label('Tangential Stress (MPa)', rotation=90, fontsize=15, labelpad=15)
cbar.ax.tick_params(labelsize=13)

ax2.set_aspect('equal')
ax2.set_xlim(-3, 3)
ax2.set_ylim(-3, 3)
ax2.set_xlabel('x (m)', fontsize=15)
ax2.set_ylabel('y (m)', fontsize=15)
ax2.set_title('Stress Contour ($\sigma_{\\theta}$)', fontsize=18, pad=10)
ax2.tick_params(axis='both', which='major', labelsize=13)

plt.tight_layout(pad=1.5)
filename = f"tunnel_stress_{args.shape}_{'hw'+str(args.hw_ratio) if args.shape=='ellipse' else ''}.png"
plt.savefig(filename, dpi=150)
print(f"✅ 결과 저장 완료: {filename}")
