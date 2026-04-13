import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os

# 1. 初始化位置

def initialize_positions(n_sheep, n_dogs, box_half):
    sheep = np.random.uniform(-box_half, box_half, (n_sheep, 2))
    dogs = np.random.uniform(-box_half, box_half, (n_dogs, 2))
    return sheep, dogs

# 2. 排斥力计算

# 2-1. 计算短程排斥力
def compute_short_range_repulsion(pos_i, pos_j, strength, range_r):
    delta = pos_i - pos_j
    dist = np.linalg.norm(delta)
    if dist == 0 or dist >= range_r:
        return np.zeros(2)
    direction = delta / dist
    force_mag = strength * (range_r - dist) / range_r
    return force_mag * direction

# 2-2. 计算边界排斥力（也属于短程排斥力的类型，但要考虑边界的方位）
def compute_boundary_repulsion(pos, strength, range_r, box_half):
    force = np.zeros(2)
    x, y = pos
    if x < -box_half + range_r:
        dist = -box_half - x
        force[0] += strength * (range_r - dist) / range_r
    elif x > box_half - range_r:
        dist = x - box_half
        force[0] -= strength * (range_r - dist) / range_r
    if y < -box_half + range_r:
        dist = -box_half - y
        force[1] += strength * (range_r - dist) / range_r
    elif y > box_half - range_r:
        dist = y - box_half
        force[1] -= strength * (range_r - dist) / range_r
    return force

# 2-3. 计算长程排斥力
def compute_long_range_repulsion(sheep_pos, dog_pos, strength, range_lambda):
    n_sheep = sheep_pos.shape[0]
    n_dogs = dog_pos.shape[0]
    forces = np.zeros_like(sheep_pos)
    for i in range(n_sheep):
        for j in range(n_dogs):
            delta = sheep_pos[i] - dog_pos[j]
            dist = np.linalg.norm(delta)
            if 0 < dist < range_lambda:
                direction = delta / dist
                force_mag = strength * (range_lambda - dist) / range_lambda
                forces[i] += force_mag * direction
    return forces

# 2-4. 计算所有排斥力的和
def compute_all_repulsions(sheep_pos, dogs_pos, params):
    n_sheep = sheep_pos.shape[0]
    n_dogs = dogs_pos.shape[0]
    box_half = params['box_size'] / 2.0
    sigma = params['sigma']
    k_SR = params['k_SR']
    lam = params['lam']
    k_T = params['k_T']

    force_sheep = np.zeros_like(sheep_pos)
    force_dogs = np.zeros_like(dogs_pos)

    # 羊-羊
    for i in range(n_sheep):
        for j in range(n_sheep):
            if i != j:
                force_sheep[i] += compute_short_range_repulsion(sheep_pos[i], sheep_pos[j], k_SR, sigma)
    # 羊-犬
    for i in range(n_sheep):
        for j in range(n_dogs):
            force_sheep[i] += compute_short_range_repulsion(sheep_pos[i], dogs_pos[j], k_SR, sigma)
            force_dogs[j] += compute_short_range_repulsion(dogs_pos[j], sheep_pos[i], k_SR, sigma)
    # 犬-犬
    for i in range(n_dogs):
        for j in range(n_dogs):
            if i != j:
                force_dogs[i] += compute_short_range_repulsion(dogs_pos[i], dogs_pos[j], k_SR, sigma)

    # 长程排斥
    force_sheep += compute_long_range_repulsion(sheep_pos, dogs_pos, k_T, lam)

    # 边界排斥
    for i in range(n_sheep):
        force_sheep[i] += compute_boundary_repulsion(sheep_pos[i], k_SR, sigma, box_half)
    for i in range(n_dogs):
        force_dogs[i] += compute_boundary_repulsion(dogs_pos[i], k_SR, sigma, box_half)

    return {'sheep': force_sheep, 'dogs': force_dogs}

# 3. 羊的位置更新

def update_sheep(sheep_pos, sheep_repulsion, D_sheep, dt):
    deterministic = sheep_repulsion * dt
    noise_std = np.sqrt(2 * D_sheep * dt)
    noise = np.random.normal(0, noise_std, sheep_pos.shape)
    new_pos = sheep_pos + deterministic + noise
    return new_pos

# 4. 牧羊犬建模

# 4-1. 目标选择
def softmax_target_selection(dog_pos, sheep_pos, F, gamma, xi):
    dist_to_dog = np.linalg.norm(sheep_pos - dog_pos, axis=1)
    visible = np.where(dist_to_dog <= xi)[0]
    if len(visible) == 0:
        return None
    visible_sheep = sheep_pos[visible]
    dist_to_F = np.linalg.norm(visible_sheep - F, axis=1)
    weights = np.exp(gamma * (dist_to_F - np.max(dist_to_F)))
    weights /= np.sum(weights)
    target = np.sum(visible_sheep * weights[:, np.newaxis], axis=0)
    return target

# 4-2.反馈控制输入与轨迹规划
def compute_desired_position(target_pos, F, delta):
    vec = target_pos - F
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return F
    direction = vec / norm
    return target_pos + delta * direction

# 4-3. 控制力驱动
def compute_dog_control_force(dog_pos, target_pos, F, delta, k_H):
    if target_pos is None:
        return np.zeros(2)
    desired = compute_desired_position(target_pos, F, delta)
    return -k_H * (dog_pos - desired)

# 4-4. 位置更新
def update_dogs(dogs_pos, sheep_pos, F, gamma, delta, xi, k_H, dogs_repulsion, D_dog, dt):
    n_dogs = dogs_pos.shape[0]
    control = np.zeros_like(dogs_pos)
    for i in range(n_dogs):
        target = softmax_target_selection(dogs_pos[i], sheep_pos, F, gamma, xi)
        control[i] = compute_dog_control_force(dogs_pos[i], target, F, delta, k_H)
    total_force = dogs_repulsion + control
    deterministic = total_force * dt
    noise_std = np.sqrt(2 * D_dog * dt)
    noise = np.random.normal(0, noise_std, dogs_pos.shape)
    new_pos = dogs_pos + deterministic + noise
    return new_pos

# 5. 围堵效果评估器

class HerdingEvaluator:
    def __init__(self, F, R_goal, threshold=0.9, sample_interval=0.5):
        self.F = np.array(F)
        self.R_goal = R_goal
        self.threshold = threshold
        self.sample_interval = sample_interval
        self.last_sample_time = 0.0
        self.converged_time = None
        self.history = []

    def compute_chi(self, sheep_pos):
        distances = np.linalg.norm(sheep_pos - self.F, axis=1)
        inside = np.sum(distances <= self.R_goal)
        return inside / len(sheep_pos)

    def update(self, current_time, sheep_pos):
        if self.converged_time is not None:
            return False
        if current_time - self.last_sample_time >= self.sample_interval - 1e-9:
            chi = self.compute_chi(sheep_pos)
            self.history.append((current_time, chi))
            self.last_sample_time = current_time
            if chi >= self.threshold and self.converged_time is None:
                self.converged_time = current_time
                return True
        return False

    def get_report(self):
        return {
            'threshold': self.threshold,
            'R_goal': self.R_goal,
            'converged_time': self.converged_time,
            'final_chi': self.history[-1][1] if self.history else None,
            'history': self.history
        }

# 6. 详细力计算（用于输出data.aff文件）

def compute_detailed_forces(sheep_pos, dogs_pos, params):
    n_sheep = sheep_pos.shape[0]
    n_dogs = dogs_pos.shape[0]
    box_half = params['box_size'] / 2.0
    sigma = params['sigma']
    lam = params['lam']
    k_SR = params['k_SR']
    k_T = params['k_T']
    k_H = params['k_H']
    gamma = params['gamma']
    delta = params['delta']
    xi = params['xi']
    F = params['F']

    # 牧羊犬控制输入
    dog_controls = []
    for i in range(n_dogs):
        target = softmax_target_selection(dogs_pos[i], sheep_pos, F, gamma, xi)
        control = compute_dog_control_force(dogs_pos[i], target, F, delta, k_H)
        dog_controls.append(control)

    dogs_detail = []
    for i in range(n_dogs):
        dogs_detail.append({
            'pos': dogs_pos[i].copy(),
            'control': dog_controls[i].copy(),
            'long_range_to_sheep': [],
            'short_range_from_boundary': [np.zeros(2) for _ in range(4)],
            'short_range_from_dogs': []
        })

    sheep_detail = []
    for i in range(n_sheep):
        sheep_detail.append({
            'pos': sheep_pos[i].copy(),
            'long_range_from_dogs': [],
            'short_range_from_boundary': [np.zeros(2) for _ in range(4)],
            'short_range_from_sheep': []
        })

    # 长程排斥（羊 ← 犬）
    for i in range(n_sheep):
        for j in range(n_dogs):
            delta = sheep_pos[i] - dogs_pos[j]
            dist = np.linalg.norm(delta)
            if 0 < dist < lam:
                direction = delta / dist
                force_mag = k_T * (lam - dist) / lam
                force_vec = force_mag * direction
                sheep_detail[i]['long_range_from_dogs'].append((j, force_vec))
                dogs_detail[j]['long_range_to_sheep'].append((i, force_vec))

    # 短程：羊-羊
    for i in range(n_sheep):
        for j in range(n_sheep):
            if i == j: continue
            delta = sheep_pos[i] - sheep_pos[j]
            dist = np.linalg.norm(delta)
            if dist == 0 or dist >= sigma: continue
            direction = delta / dist
            force_mag = k_SR * (sigma - dist) / sigma
            force_vec = force_mag * direction
            sheep_detail[i]['short_range_from_sheep'].append((j, force_vec))

    # 短程：犬-犬
    for i in range(n_dogs):
        for j in range(n_dogs):
            if i == j: continue
            delta = dogs_pos[i] - dogs_pos[j]
            dist = np.linalg.norm(delta)
            if dist == 0 or dist >= sigma: continue
            direction = delta / dist
            force_mag = k_SR * (sigma - dist) / sigma
            force_vec = force_mag * direction
            dogs_detail[i]['short_range_from_dogs'].append((j, force_vec))

    # 短程：羊-犬（相互）
    for i in range(n_sheep):
        for j in range(n_dogs):
            delta = sheep_pos[i] - dogs_pos[j]
            dist = np.linalg.norm(delta)
            if dist == 0 or dist >= sigma: continue
            direction = delta / dist
            force_mag = k_SR * (sigma - dist) / sigma
            force_vec = force_mag * direction
            sheep_detail[i]['short_range_from_sheep'].append(('dog', j, force_vec))
            dogs_detail[j]['short_range_from_dogs'].append(('sheep', i, -force_vec))

    # 边界排斥（短程）
    for idx, pos in enumerate(sheep_pos):
        if pos[0] < -box_half + sigma:
            dist = -box_half - pos[0]
            force_mag = k_SR * (sigma - dist) / sigma
            sheep_detail[idx]['short_range_from_boundary'][0] = np.array([force_mag, 0.0])
        if pos[0] > box_half - sigma:
            dist = pos[0] - box_half
            force_mag = k_SR * (sigma - dist) / sigma
            sheep_detail[idx]['short_range_from_boundary'][2] = np.array([-force_mag, 0.0])
        if pos[1] > box_half - sigma:
            dist = pos[1] - box_half
            force_mag = k_SR * (sigma - dist) / sigma
            sheep_detail[idx]['short_range_from_boundary'][1] = np.array([0.0, -force_mag])
        if pos[1] < -box_half + sigma:
            dist = -box_half - pos[1]
            force_mag = k_SR * (sigma - dist) / sigma
            sheep_detail[idx]['short_range_from_boundary'][3] = np.array([0.0, force_mag])

    for idx, pos in enumerate(dogs_pos):
        if pos[0] < -box_half + sigma:
            dist = -box_half - pos[0]
            force_mag = k_SR * (sigma - dist) / sigma
            dogs_detail[idx]['short_range_from_boundary'][0] = np.array([force_mag, 0.0])
        if pos[0] > box_half - sigma:
            dist = pos[0] - box_half
            force_mag = k_SR * (sigma - dist) / sigma
            dogs_detail[idx]['short_range_from_boundary'][2] = np.array([-force_mag, 0.0])
        if pos[1] > box_half - sigma:
            dist = pos[1] - box_half
            force_mag = k_SR * (sigma - dist) / sigma
            dogs_detail[idx]['short_range_from_boundary'][1] = np.array([0.0, -force_mag])
        if pos[1] < -box_half + sigma:
            dist = -box_half - pos[1]
            force_mag = k_SR * (sigma - dist) / sigma
            dogs_detail[idx]['short_range_from_boundary'][3] = np.array([0.0, force_mag])

    return dogs_detail, sheep_detail


# 7. 主程序

def main():
    print("===== 放羊模拟 =====")
    n_sheep = int(input("请输入羊的数量 n: "))
    n_dogs = int(input("请输入牧羊犬的数量 m: "))

    # 仿真参数设定
    params = {
        'box_size': 200.0,
        'sigma': 10.0,
        'k_SR': 300.0,
        'lam': 5.0,
        'k_T': 15.0,
        'gamma': 15.0,
        'delta': 1.0,
        'xi': 250.0,
        'k_H': 12.50,
        'D_sheep': 0.05,
        'D_dog': 0.05,
        'dt': 0.04,
        'F': np.array([0.0, 0.0])
    }

    R_goal = 20.0
    threshold = 0.9
    sample_interval = 0.2  # 采样间隔（秒）

    box_half = params['box_size'] / 2.0
    sheep_pos, dogs_pos = initialize_positions(n_sheep, n_dogs, box_half)
    evaluator = HerdingEvaluator(params['F'], R_goal, threshold, sample_interval)

    # 数据文件（指定 utf-8 编码）
    data_file = os.path.join(os.getcwd(), "data.aff")
    with open(data_file, 'w', encoding='utf-8') as f:
        f.write("# Shepherding simulation data\n")
        f.write("# Format: each frame begins with {t=...}\n")

    sheep_history = []
    dog_history = []
    time_history = []
    chi_history = []

    time = 0.0
    max_sim_time = 180.0
    steps_per_sample = int(sample_interval / params['dt'])
    converged = False

    print("正在运行仿真...")
    frame_count = 0
    while time < max_sim_time and not converged:
        # 推进到下一个采样时刻
        for _ in range(steps_per_sample):
            if time >= max_sim_time or converged:
                break
            forces = compute_all_repulsions(sheep_pos, dogs_pos, params)
            sheep_pos = update_sheep(sheep_pos, forces['sheep'], params['D_sheep'], params['dt'])
            dogs_pos = update_dogs(dogs_pos, sheep_pos, params['F'], params['gamma'],
                                   params['delta'], params['xi'], params['k_H'],
                                   forces['dogs'], params['D_dog'], params['dt'])
            time += params['dt']
            if not converged:
                chi_now = evaluator.compute_chi(sheep_pos)
                if chi_now >= threshold:
                    converged = True
                    evaluator.converged_time = time

        # 采样：计算详细力并写入文件
        dogs_detail, sheep_detail = compute_detailed_forces(sheep_pos, dogs_pos, params)
        chi = evaluator.compute_chi(sheep_pos)

        # 写入 data.aff
        with open(data_file, 'a', encoding='utf-8') as f:
            f.write(f"{{t={time:.3f}\n")
            # 牧羊犬部分
            for d_idx, d in enumerate(dogs_detail):
                f.write(f"    [H{d_idx + 1}(牧羊犬), \n")
                f.write(f"        *({d['pos'][0]:.3f}, {d['pos'][1]:.3f})*, \n")
                for (s_idx, force) in d['long_range_to_sheep']:
                    f.write(f"        (T{s_idx + 1}(对羊{s_idx + 1}), *({force[0]:.3f}, {force[1]:.3f})*), \n")
                f.write(f"        控制输入: *({d['control'][0]:.3f}, {d['control'][1]:.3f})*\n")
                f.write(f"    ],\n")
            # 羊部分
            for s_idx, s in enumerate(sheep_detail):
                f.write(f"    [T{s_idx + 1}(羊), \n")
                f.write(f"        *({s['pos'][0]:.3f}, {s['pos'][1]:.3f})*, \n")
                for (d_idx, force) in s['long_range_from_dogs']:
                    f.write(f"        (H{d_idx + 1}(来自犬{d_idx + 1}), *({force[0]:.3f}, {force[1]:.3f})*), \n")
                boundaries = ['左边界', '上边界', '右边界', '下边界']
                for b_idx, force in enumerate(s['short_range_from_boundary']):
                    if np.linalg.norm(force) > 1e-6:
                        f.write(
                            f"        (B{b_idx + 1}(来自{boundaries[b_idx]}), *({force[0]:.3f}, {force[1]:.3f})*), \n")
                for item in s['short_range_from_sheep']:
                    if isinstance(item[0], int):
                        other_idx = item[0]
                        force = item[1]
                        f.write(
                            f"        (T{other_idx + 1}(来自羊{other_idx + 1}), *({force[0]:.3f}, {force[1]:.3f})*), \n")
                    else:  # ('dog', j)
                        _, dog_j, force = item
                        f.write(f"        (H{dog_j + 1}(来自犬{dog_j + 1}), *({force[0]:.3f}, {force[1]:.3f})*), \n")
                f.write(f"    ],\n")
            # 围堵评估
            conv_str = f"{evaluator.converged_time:.3f}" if evaluator.converged_time else "None"
            f.write(f"    [*围堵效果评估*: χ={chi:.3f}, 收敛时刻={conv_str}]\n")
            f.write(f"}},\n")

        # 存储动画数据
        sheep_history.append(sheep_pos.copy())
        dog_history.append(dogs_pos.copy())
        time_history.append(time)
        chi_history.append(chi)
        frame_count += 1
        if frame_count % 10 == 0:
            print(f"已处理 {frame_count} 帧，时间 {time:.1f} 秒，当前 χ={chi:.3f}")

        if converged:
            print(f"围堵成功！收敛时间 {evaluator.converged_time:.2f} 秒")
            break

    if not converged:
        print(f"仿真结束，未能在 {max_sim_time} 秒内达到阈值，最终 χ={chi:.3f}")

    # 确保至少有一帧
    if len(sheep_history) == 0:
        print("警告：未生成任何采样帧，将使用初始状态作为一帧。")
        sheep_history.append(sheep_pos.copy())
        dog_history.append(dogs_pos.copy())
        time_history.append(0.0)
        chi_history.append(evaluator.compute_chi(sheep_pos))

    # 输出报告
    report = evaluator.get_report()
    final_chi = report['final_chi']
    if final_chi is None and chi_history:
        final_chi = chi_history[-1]
    elif final_chi is None:
        final_chi = 0.0

    print("\n===== 围堵效果报告 =====")
    print(f"阈值: {report['threshold']}")
    print(f"围堵半径: {report['R_goal']}")
    if report['converged_time'] is not None:
        print(f"收敛时间: {report['converged_time']:.2f} 秒")
    else:
        print(f"未能在 {max_sim_time} 秒内达到阈值")
    print(f"最终围堵分数: {final_chi:.3f}")
    print(f"数据已保存至: {data_file}")

    # 创建动画
    print("正在生成动画...")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(-box_half, box_half)
    ax.set_ylim(-box_half, box_half)
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_title("Shepherding Simulation")
    goal_circle = plt.Circle(params['F'], R_goal, color='green', alpha=0.2)
    ax.add_patch(goal_circle)
    ax.plot(params['F'][0], params['F'][1], 'g*', markersize=12, label='Goal')
    sheep_scat = ax.scatter([], [], c='blue', s=30, label='Sheep')
    dog_scat = ax.scatter([], [], c='red', s=50, marker='s', label='Dogs')
    ax.legend()
    info_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, verticalalignment='top',
                        fontsize=10, bbox=dict(facecolor='white', alpha=0.7))

    def animate(i):
        sheep_scat.set_offsets(sheep_history[i])
        dog_scat.set_offsets(dog_history[i])
        status = f"Time: {time_history[i]:.1f}s\nχ = {chi_history[i]:.3f}"
        if evaluator.converged_time:
            status += f"\nConverged at {evaluator.converged_time:.1f}s"
        else:
            status += "\nNot converged"
        info_text.set_text(status)
        return sheep_scat, dog_scat, info_text

    ani = FuncAnimation(fig, animate, frames=len(sheep_history), interval=sample_interval * 1000, repeat=False)
    plt.show()
    ani.save('shepherding.gif', writer='pillow', fps=5)
    print("动画已保存为 shepherding.gif")


if __name__ == "__main__":
    main()