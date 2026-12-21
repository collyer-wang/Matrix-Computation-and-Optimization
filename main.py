"""
main.py
主实验程序：WHU-TLS 真实点云 ICP 与 FPFH + RANSAC + ICP 对比实验

实验 A 至 E 分别比较基准精度、旋转扰动、点保留比例、测量噪声和采样上限。
数据目录与单项运行方法见 README.md。
"""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

# ══════════════════════════════════════════════════════════════
# ★★★ 用户配置区域（根据需要修改这里）★★★
# ══════════════════════════════════════════════════════════════

# ── WHU-TLS 数据配置 ──────────────────────────────────────────
REAL_DATA_CONFIG = {
    'scene_dir': './data/WHU-TLS/3-Mountain',# 场景目录
    'scan_id_src' : 1,       # 源站编号
    'scan_id_tgt' : 2,       # 目标站编号（必须是已有真值对！）
    'use_raw'     : True,    # True=原始点云  False=已对齐点云
    'max_points'  : 20000,   # 每站最大加载点数
    'voxel_size'  : 0.05,    # 归一化坐标下体素尺寸
    'use_dong2018': False,   # 是否使用 Dong2018 版真值
}

# ── 全局实验参数 ───────────────────────────────────────────────
N_TRIALS = 5      # 重复次数（WHU-TLS加载慢，适当减少）

# WHU-TLS 坐标归一化后，阈值与合成数据不同：
# 归一化空间中点云尺度≈2，旋转误差阈值保持15°
# 平移误差阈值放宽到0.1（原始长度等于归一化误差乘以本次 scale）
RE_THRESHOLD  = 15.0   # 旋转误差阈值（°）
TE_THRESHOLD  = 0.10   # 平移误差阈值（归一化坐标）

# ══════════════════════════════════════════════════════════════
# 模块导入
# ══════════════════════════════════════════════════════════════

from icp_method import run_icp
from lp_icp_method   import run_lp_icp
from evaluator       import evaluate_single, compute_summary
from visualizer      import (
    visualize_registration,
    plot_metric_vs_condition,
    plot_summary_bar,
    plot_speed_comparison,
    print_results_table,
)

# ══════════════════════════════════════════════════════════════
#统一数据接口（修改此函数以适配 WHU-TLS）
# ══════════════════════════════════════════════════════════════

def get_experiment_pair(
    overlap_ratio: float = 1.0,
    rotation_deg:float = 0.0,
    noise_std:     float = 0.0,
    seed:          int   = 42,
    max_points:    int | None = None,
):
    """
    统一数据接口（WHU-TLS 版）

    WHU-TLS 真实数据已自带真值变换，rotation_deg/noise_std
    作为"额外扰动"叠加在真值之上，用于实验B/C/D的受控测试。
    """

    from real_data_loader import create_real_experiment_pair
    config = REAL_DATA_CONFIG.copy()
    if max_points is not None:
        config["max_points"] = max_points
    return create_real_experiment_pair(
        overlap_ratio = overlap_ratio,
        rotation_deg  = rotation_deg,
        noise_std     = noise_std,
        seed          = seed,
        **config
    )

# ══════════════════════════════════════════════════════════════
# 单次实验核心函数（参数适配 WHU-TLS 尺度）
# ══════════════════════════════════════════════════════════════

def run_single_trial(
    overlap_ratio: float = 1.0,
    rotation_deg:  float = 0.0,
    noise_std:     float = 0.0,
    seed:          int   = 42,
    visualize:     bool  = False,
    max_points:    int | None = None,
) -> dict:
    """运行一次完整配准实验（ICP + LP-ICP）"""

    source, target, T_gt = get_experiment_pair(
        overlap_ratio = overlap_ratio,
        rotation_deg  = rotation_deg,
        noise_std     = noise_std,
        seed          = seed,
        max_points    = max_points,
    )

    # 两种方法共用同一对点云。固定 Open3D 的随机种子用于特征匹配。
    o3d.utility.random.seed(seed)

    # ── 传统ICP（参数适配 WHU-TLS 归一化坐标尺度）─────────────
    # 归一化后包围盒对角线为 2，搜索半径设为 0.05
    icp_out = run_icp(
        source, target,
        max_correspondence_distance = 0.05,
        max_iteration= 100,
        use_point_to_plane          = True
    )

    # ── LP-ICP（FPFH+RANSAC 粗配准，适配真实 TLS 场景）──────────
    lpicp_out = run_lp_icp(
        source, target,
        voxel_size        = REAL_DATA_CONFIG['voxel_size'] or 0.05,
        max_iteration_icp = 100
    )

    icp_eval= evaluate_single(icp_out['T_pred'],   T_gt)
    lpicp_eval = evaluate_single(lpicp_out['T_pred'], T_gt)

    icp_result = {
        **icp_eval,
        'time'   : icp_out['time'],
        'fitness': icp_out['fitness'],
        'rmse'   : icp_out['inlier_rmse']
    }
    lpicp_result = {
        **lpicp_eval,
        'time'   : lpicp_out['time'],
        'fitness': lpicp_out['fitness'],
        'rmse'   : lpicp_out['inlier_rmse']
    }

    if visualize:
        visualize_registration(source, target, icp_out['T_pred'],T_gt,title='ICP Registration Result')
        visualize_registration(source, target, lpicp_out['T_pred'], T_gt,
                               title='FPFH + RANSAC + ICP Registration Result',
                               save_path='lp-icp_registration_result.png')

    return {'icp': icp_result, 'lpicp': lpicp_result}

# ══════════════════════════════════════════════════════════════
# 实验 A：精度基准测试
# ══════════════════════════════════════════════════════════════

def experiment_A_baseline():
    """
    实验A：基准精度测试

    使用 WHU-TLS 原始真值变换（无额外扰动），
    测试两种算法在所选点云对上的配准精度。
    """
    print("\n" + "█" * 60)
    print("  Experiment A: Baseline Accuracy Test")
    print("  实验A：WHU-TLS 精度基准测试（真实真值变换）")
    print(f"  场景: {Path(REAL_DATA_CONFIG['scene_dir']).name} | "
          f"站{REAL_DATA_CONFIG['scan_id_src']}→站{REAL_DATA_CONFIG['scan_id_tgt']}")
    print("█" * 60)

    icp_results, lpicp_results = [], []

    for i in range(N_TRIALS):
        print(f"  Trial {i+1}/{N_TRIALS} ...", end='\r')
        out = run_single_trial(
            overlap_ratio = 1.0,
            rotation_deg  = 0.0,   # WHU-TLS 真实场景，不加额外旋转
            noise_std     = 0.0,
            seed          = i,
            visualize     = (i == 0)
        )
        icp_results.append(out['icp'])
        lpicp_results.append(out['lpicp'])

    print(f"  完成 {N_TRIALS} 次实验                ")

    summary_icp   = compute_summary(icp_results,   RE_THRESHOLD, TE_THRESHOLD)
    summary_lpicp = compute_summary(lpicp_results, RE_THRESHOLD, TE_THRESHOLD)

    print_results_table(summary_icp, summary_lpicp,
                        "Experiment A: WHU-TLS Baseline |实验A：WHU-TLS 基准精度")
    plot_summary_bar(summary_icp, summary_lpicp,save_path='result_A_baseline.png')
    return summary_icp, summary_lpicp

def experiment_B_rotation():
    """
    实验B：旋转鲁棒性测试

    在WHU-TLS 真值变换基础上叠加额外旋转扰动，
    模拟初始位姿估计误差不同时的配准表现。
    """
    print("\n" + "█" * 60)
    print("  Experiment B: Rotation Robustness Test")
    print("  实验B：旋转扰动鲁棒性（WHU-TLS + 额外旋转）")
    print("█" * 60)

    # WHU-TLS 本身已有真实相对旋转，这里叠加额外扰动
    rotation_levels = [0, 5, 10, 20, 30, 45, 60, 90]
    icp_summaries, lpicp_summaries = [], []

    for rot in rotation_levels:
        icp_results, lpicp_results = [], []
        for i in range(N_TRIALS):
            out = run_single_trial(rotation_deg=rot, seed=i)
            icp_results.append(out['icp'])
            lpicp_results.append(out['lpicp'])

        s_icp   = compute_summary(icp_results,   RE_THRESHOLD, TE_THRESHOLD)
        s_lpicp = compute_summary(lpicp_results, RE_THRESHOLD, TE_THRESHOLD)
        icp_summaries.append(s_icp)
        lpicp_summaries.append(s_lpicp)
        print(f"  旋转扰动 {rot:3d}° → "
              f"ICP RR={s_icp['RR']:5.1f}%  FPFH + RANSAC + ICP RR={s_lpicp['RR']:5.1f}%")

    plot_metric_vs_condition(
        rotation_levels, icp_summaries, lpicp_summaries,
        x_label        = 'Extra Rotation Perturbation (°) |额外旋转扰动 (°)',
        condition_name = 'Rotation | 旋转',
        save_path      = 'result_B_rotation.png'
    )
    return icp_summaries, lpicp_summaries

def experiment_C_overlap():
    """
    实验C：按到联合质心的距离裁剪两站点云，比较不同点保留比例下的配准。
    """
    print("\n" + "█" * 60)
    print("  Experiment C: Point Retention")
    print("  实验C：点保留比例对配准的影响")
    print("█" * 60)

    overlap_levels = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3]
    icp_summaries, lpicp_summaries = [], []

    for ov in overlap_levels:
        icp_results, lpicp_results = [], []
        for i in range(N_TRIALS):
            out = run_single_trial(overlap_ratio=ov, seed=i)
            icp_results.append(out['icp'])
            lpicp_results.append(out['lpicp'])

        s_icp   = compute_summary(icp_results,   RE_THRESHOLD, TE_THRESHOLD)
        s_lpicp = compute_summary(lpicp_results, RE_THRESHOLD, TE_THRESHOLD)
        icp_summaries.append(s_icp)
        lpicp_summaries.append(s_lpicp)
        print(f"  点保留比例 {ov:.0%} → "
              f"ICP RR={s_icp['RR']:5.1f}%  FPFH + RANSAC + ICP RR={s_lpicp['RR']:5.1f}%")

    plot_metric_vs_condition(
        overlap_levels, icp_summaries, lpicp_summaries,
        x_label        = 'Point Retention Ratio | 点保留比例',
        condition_name = 'Point retention | 点保留比例',
        save_path      = 'result_C_overlap.png',
        invert_x = True
    )
    return icp_summaries, lpicp_summaries

def experiment_D_noise():
    """
    实验D：测量噪声鲁棒性测试

    在归一化坐标下对两站独立叠加各向同性高斯噪声。
    """
    print("\n" + "█" * 60)
    print("  Experiment D: Noise Robustness Test")
    print("  实验D：测量噪声鲁棒性（归一化坐标系）")
    print("█" * 60)

    noise_levels = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]
    icp_summaries, lpicp_summaries = [], []

    for ns in noise_levels:
        icp_results, lpicp_results = [], []
        for i in range(N_TRIALS):
            out = run_single_trial(noise_std=ns, seed=i)
            icp_results.append(out['icp'])
            lpicp_results.append(out['lpicp'])

        s_icp   = compute_summary(icp_results,   RE_THRESHOLD, TE_THRESHOLD)
        s_lpicp = compute_summary(lpicp_results, RE_THRESHOLD, TE_THRESHOLD)
        icp_summaries.append(s_icp)
        lpicp_summaries.append(s_lpicp)
        print(f"  噪声σ={ns:.3f} → "
              f"ICP RR={s_icp['RR']:5.1f}%  FPFH + RANSAC + ICP RR={s_lpicp['RR']:5.1f}%")

    plot_metric_vs_condition(
        noise_levels, icp_summaries, lpicp_summaries,
        x_label        = 'Noise Std Dev σ | 噪声标准差',
        condition_name = 'Noise Level | 噪声强度',
        save_path      = 'result_D_noise.png'
    )
    return icp_summaries, lpicp_summaries

def experiment_E_speed():
    """
    实验E：速度测试（不同点数规模）

    通过调整 max_points 控制点云规模，
    测试两种算法的计算时间随点数的变化趋势。
    """
    print("\n" + "█" * 60)
    print("  Experiment E: Speed vs Point Cloud Size")
    print("  实验E：速度测试（不同点数规模）")
    print("█" * 60)

    point_sizes= [2000, 5000, 10000, 20000, 30000]
    icp_times, lpicp_times = [], []
    icp_stds,  lpicp_stds  = [], []

    for n in point_sizes:
        t_icp_list, t_lpicp_list = [], []

        for i in range(N_TRIALS):
            out = run_single_trial(seed=i, max_points=n)
            t_icp_list.append(out['icp']['time'])
            t_lpicp_list.append(out['lpicp']['time'])

        icp_times.append(np.mean(t_icp_list))
        lpicp_times.append(np.mean(t_lpicp_list))
        icp_stds.append(np.std(t_icp_list))
        lpicp_stds.append(np.std(t_lpicp_list))
        print(f"  采样上限 {n:6d} 点 → ICP {icp_times[-1]:.3f}s | "
              f"FPFH + RANSAC + ICP {lpicp_times[-1]:.3f}s")

    plot_speed_comparison(
        point_sizes, icp_times, lpicp_times,
        icp_stds,    lpicp_stds,
        save_path = 'result_E_speed.png'
    )
    return icp_times, lpicp_times

# ══════════════════════════════════════════════════════════════
# 主程序入口
# ══════════════════════════════════════════════════════════════

def main():
    global N_TRIALS
    experiments = {
        "A": experiment_A_baseline,
        "B": experiment_B_rotation,
        "C": experiment_C_overlap,
        "D": experiment_D_noise,
        "E": experiment_E_speed,
    }
    parser = argparse.ArgumentParser(description="WHU-TLS 点云配准对比实验")
    parser.add_argument("--scene", default=REAL_DATA_CONFIG["scene_dir"], help="场景目录")
    parser.add_argument("--pair", type=int, nargs=2, metavar=("SRC", "TGT"),
                        default=(REAL_DATA_CONFIG["scan_id_src"], REAL_DATA_CONFIG["scan_id_tgt"]))
    parser.add_argument("--trials", type=int, default=N_TRIALS, help="每项条件下的重复次数")
    parser.add_argument("--experiments", nargs="+", choices=list(experiments),
                        default=list(experiments), help="选择一项或多项实验，默认依次运行 A 至 E")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials 至少为 1")
    N_TRIALS = args.trials
    REAL_DATA_CONFIG.update(scene_dir=args.scene, scan_id_src=args.pair[0], scan_id_tgt=args.pair[1])

    print(f"WHU-TLS | {args.scene} | {args.pair[0]} → {args.pair[1]} | 每组 {N_TRIALS} 次")
    print(f"成功判据：RE < {RE_THRESHOLD}° 且 TE < {TE_THRESHOLD}（归一化坐标）")
    for name in args.experiments:
        try:
            experiments[name]()
        except FileNotFoundError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
