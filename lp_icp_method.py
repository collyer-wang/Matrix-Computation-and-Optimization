"""课程项目中的特征引导配准。
保留原函数名 run_lp_icp。实际流程为 FPFH 特征匹配、RANSAC 粗配准和点到面 ICP。
"""

import time
import numpy as np
import open3d as o3d

def compute_fpfh_features(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float = 0.05
) -> tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    """
    计算 FPFH 特征描述符

    FPFH 通过统计每个点邻域内法线方向的分布，
    生成一个 33 维的直方图向量，描述该点的局部几何形状。
    几何形状相似的点 → FPFH 向量相似 → 特征空间距离小

    Parameters
    ----------
    pcd        : 输入点云（已估计法线）
    voxel_size : 体素下采样尺寸（控制计算精度与速度的平衡）

    Returns
    -------
    pcd_down, fpfh : 降采样点云和对应的 FPFH 特征对象
    """
    # 下采样：用体素格（小方格）均匀化点云密度
    # 避免密集区域的点主导特征匹配
    pcd_down = pcd.voxel_down_sample(voxel_size)

    # 重新估计法线（下采样后需要重算）
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 2,  # 搜索半径 = 2倍体素尺寸
            max_nn=30
        )
    )

    # 计算 FPFH 特征
    # radius = 5倍体素尺寸，覆盖足够大的局部邻域
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * 5,
            max_nn=100
        )
    )
    return pcd_down, fpfh

def run_lp_icp(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_size: float = 0.05,
    max_iteration_icp: int = 200,
    ransac_n: int = 4,
    ransac_max_iter: int = 4000000,
    ransac_confidence: float = 0.999
) -> dict:
    """
    运行 FPFH + RANSAC + ICP 配准

    Parameters
    ----------
    source            : 源点云
    target            : 目标点云
    voxel_size        : 特征提取的体素尺寸
    max_iteration_icp : ICP 精细配准最大迭代次数
    ransac_n          : RANSAC 每次随机采样的点对数
    ransac_max_iter   : RANSAC 最大迭代次数
    ransac_confidence : RANSAC 置信度

    Returns
    -------
    dict 包含各阶段耗时和最终结果
    """
    t_total_start = time.perf_counter()

    # ══════════════════════════════════════════════════════════
    # Step 1: FPFH 特征提取
    # ══════════════════════════════════════════════════════════
    t0 = time.perf_counter()

    source_down, source_fpfh = compute_fpfh_features(source, voxel_size)
    target_down, target_fpfh = compute_fpfh_features(target, voxel_size)

    t_feature = time.perf_counter() - t0

    # ══════════════════════════════════════════════════════════
    # Step 2: 特征匹配 + RANSAC 粗配准
    # ══════════════════════════════════════════════════════════
    t0 = time.perf_counter()

    # 粗配准的空间距离阈值（归一化坐标）
    distance_threshold = voxel_size * 1.5

    # RANSAC 配准：
    #   - 随机采样 ransac_n 个点对
    #   - 用它们估计变换
    #   - 统计支持该变换的内点数（称为共识度）
    #   - 反复迭代，保留共识度最高的变换
    result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down,
        source_fpfh, target_fpfh,
        mutual_filter=True,                         # 互近邻过滤
        max_correspondence_distance=distance_threshold,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=ransac_n,
        checkers=[
            # 检查器1：对应点之间的边长比例要一致（排除畸变匹配）
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            # 检查器2：对应点之间的距离不能超过阈值
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
            ransac_max_iter, ransac_confidence
        )
    )

    T_coarse = np.array(result_ransac.transformation)  # 粗配准结果
    t_coarse = time.perf_counter() - t0

    # ══════════════════════════════════════════════════════════
    # Step 3: ICP 精细配准（以粗配准结果为初始值）
    # ══════════════════════════════════════════════════════════
    t0 = time.perf_counter()

    # 精细配准使用更小的搜索距离，提升精度
    result_icp = o3d.pipelines.registration.registration_icp(
        source, target,
        voxel_size * 0.4,                           # 精细阶段搜索半径更小
        T_coarse,                                   # 以粗配准为起点！
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iteration_icp)
    )

    t_fine = time.perf_counter() - t0

    total_time = time.perf_counter() - t_total_start

    return {
        'T_pred'      : np.array(result_icp.transformation),
        'T_coarse'    : T_coarse,
        'time'        : total_time,
        'time_feature': t_feature,
        'time_coarse' : t_coarse,
        'time_fine'   : t_fine,
        'fitness'     : result_icp.fitness,
        'inlier_rmse' : result_icp.inlier_rmse,
        'ransac_fitness': result_ransac.fitness,
    }
