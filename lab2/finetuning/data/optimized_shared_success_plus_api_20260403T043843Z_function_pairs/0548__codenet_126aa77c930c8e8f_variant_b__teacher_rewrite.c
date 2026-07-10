/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0548
 * Dataset record id: teacher::codenet_126aa77c930c8e8f_variant_b::grounded_direct_v1
 * sample_id: codenet_126aa77c930c8e8f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int smooth_tile_field(int n, int m, const int src[n][m], int dst[n][m], int edge_weight)
{
    if (n <= 0 || m <= 0) return 0;
    if (edge_weight < 0) edge_weight = 0;
    if (edge_weight > 4) edge_weight = 4;

    const int dir[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    int changed = 0;

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j) {
            int neighbor_sum = 0;
            int neighbor_cnt = 0;
            for (int d = 0; d < 4; ++d) {
                int ni = i + dir[d][0];
                int nj = j + dir[d][1];
                if (ni >= 0 && ni < n && nj >= 0 && nj < m) {
                    neighbor_sum += src[ni][nj];
                    ++neighbor_cnt;
                }
            }

            int neighbor_avg = neighbor_cnt ? neighbor_sum / neighbor_cnt : src[i][j];

            int block_i = (i / 2) * 2;
            int block_j = (j / 2) * 2;
            int block_sum = 0;
            int block_cnt = 0;
            for (int bi = block_i; bi < block_i + 2 && bi < n; ++bi) {
                for (int bj = block_j; bj < block_j + 2 && bj < m; ++bj) {
                    block_sum += src[bi][bj];
                    ++block_cnt;
                }
            }

            int block_avg = block_cnt ? block_sum / block_cnt : src[i][j];
            int mixed = (src[i][j] * (4 - edge_weight) + neighbor_avg * edge_weight + block_avg) / 5;

            int diff = mixed - src[i][j];
            if (diff < 0) diff = -diff;
            if (diff > 3) mixed = (mixed + src[i][j]) / 2;

            dst[i][j] = mixed;
            if (dst[i][j] != src[i][j]) ++changed;
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_tile_field(int n, int m, const int src[n][m], int dst[n][m], int edge_weight)
{
    if (n <= 0 || m <= 0) return 0;
    if (edge_weight < 0) edge_weight = 0;
    if (edge_weight > 4) edge_weight = 4;

    int changed = 0;
    const int w_cur = 4 - edge_weight;

    for (int i = 0; i < n; ++i) {
        if (i == 0 || i == n - 1 || n < 3 || m < 3) {
            for (int j = 0; j < m; ++j) {
                int neighbor_sum = 0;
                int neighbor_cnt = 0;
                if (i > 0) {
                    neighbor_sum += src[i - 1][j];
                    ++neighbor_cnt;
                }
                if (i + 1 < n) {
                    neighbor_sum += src[i + 1][j];
                    ++neighbor_cnt;
                }
                if (j > 0) {
                    neighbor_sum += src[i][j - 1];
                    ++neighbor_cnt;
                }
                if (j + 1 < m) {
                    neighbor_sum += src[i][j + 1];
                    ++neighbor_cnt;
                }

                int cur = src[i][j];
                int neighbor_avg = neighbor_cnt ? (neighbor_sum / neighbor_cnt) : cur;

                int block_i = (i / 2) * 2;
                int block_j = (j / 2) * 2;
                int block_sum = 0;
                int block_cnt = 0;
                for (int bi = block_i; bi < block_i + 2 && bi < n; ++bi) {
                    for (int bj = block_j; bj < block_j + 2 && bj < m; ++bj) {
                        block_sum += src[bi][bj];
                        ++block_cnt;
                    }
                }

                int block_avg = block_cnt ? (block_sum / block_cnt) : cur;
                int mixed = (cur * w_cur + neighbor_avg * edge_weight + block_avg) / 5;

                int diff = mixed - cur;
                if (diff < 0) diff = -diff;
                if (diff > 3) mixed = (mixed + cur) / 2;

                dst[i][j] = mixed;
                if (mixed != cur) ++changed;
            }
            continue;
        }

        int block_i = (i & ~1);
        const int *row = src[i];
        const int *up = src[i - 1];
        const int *down = src[i + 1];
        const int *block0 = src[block_i];
        const int *block1 = src[block_i + 1];

        for (int j = 0; j < m; j += (m - 1)) {
            int neighbor_sum = 0;
            int neighbor_cnt = 0;
            neighbor_sum += src[i - 1][j];
            neighbor_sum += src[i + 1][j];
            neighbor_cnt += 2;
            if (j > 0) {
                neighbor_sum += src[i][j - 1];
                ++neighbor_cnt;
            }
            if (j + 1 < m) {
                neighbor_sum += src[i][j + 1];
                ++neighbor_cnt;
            }

            int cur = src[i][j];
            int neighbor_avg = neighbor_sum / neighbor_cnt;

            int block_j = (j / 2) * 2;
            int block_sum = src[block_i][block_j] + src[block_i + 1][block_j];
            int block_cnt = 2;
            if (block_j + 1 < m) {
                block_sum += src[block_i][block_j + 1] + src[block_i + 1][block_j + 1];
                block_cnt += 2;
            }

            int block_avg = block_sum / block_cnt;
            int mixed = (cur * w_cur + neighbor_avg * edge_weight + block_avg) / 5;

            int diff = mixed - cur;
            if (diff < 0) diff = -diff;
            if (diff > 3) mixed = (mixed + cur) / 2;

            dst[i][j] = mixed;
            if (mixed != cur) ++changed;
        }

        int j = 1;
        while (j < m - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - 1 - j));

            vint32m1_t vcur = __riscv_vle32_v_i32m1(row + j, vl);
            vint32m1_t vup = __riscv_vle32_v_i32m1(up + j, vl);
            vint32m1_t vdown = __riscv_vle32_v_i32m1(down + j, vl);

            int left_fill = row[j - 1];
            int right_fill = row[j + (int)vl];
            vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(vcur, left_fill, vl);
            vint32m1_t vright = __riscv_vslide1down_vx_i32m1(vcur, right_fill, vl);

            vint32m1_t vnsum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vleft, vright, vl), __riscv_vadd_vv_i32m1(vup, vdown, vl), vl);
            vint32m1_t vnsign = __riscv_vsra_vx_i32m1(vnsum, 31, vl);
            vint32m1_t vnbias = __riscv_vand_vx_i32m1(vnsign, 3, vl);
            vint32m1_t vnavg = __riscv_vsra_vx_i32m1(__riscv_vadd_vv_i32m1(vnsum, vnbias, vl), 2, vl);

            vint32m1_t vblock0 = __riscv_vle32_v_i32m1(block0 + j, vl);
            vint32m1_t vblock1 = __riscv_vle32_v_i32m1(block1 + j, vl);

            int b0_prev_fill = block0[j - 1];
            int b0_next_fill = block0[j + (int)vl];
            int b1_prev_fill = block1[j - 1];
            int b1_next_fill = block1[j + (int)vl];

            vint32m1_t vb0_prev = __riscv_vslide1up_vx_i32m1(vblock0, b0_prev_fill, vl);
            vint32m1_t vb0_next = __riscv_vslide1down_vx_i32m1(vblock0, b0_next_fill, vl);
            vint32m1_t vb1_prev = __riscv_vslide1up_vx_i32m1(vblock1, b1_prev_fill, vl);
            vint32m1_t vb1_next = __riscv_vslide1down_vx_i32m1(vblock1, b1_next_fill, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (unsigned)j, vl);
            vuint32m1_t vpar = __riscv_vand_vx_u32m1(vcol, 1u, vl);
            vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);

            vint32m1_t vb0_partner = __riscv_vmerge_vvm_i32m1(vb0_prev, vb0_next, meven, vl);
            vint32m1_t vb1_partner = __riscv_vmerge_vvm_i32m1(vb1_prev, vb1_next, meven, vl);

            vint32m1_t vbsum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vblock0, vb0_partner, vl), __riscv_vadd_vv_i32m1(vblock1, vb1_partner, vl), vl);
            vint32m1_t vbsign = __riscv_vsra_vx_i32m1(vbsum, 31, vl);
            vint32m1_t vbbias = __riscv_vand_vx_i32m1(vbsign, 3, vl);
            vint32m1_t vbavg = __riscv_vsra_vx_i32m1(__riscv_vadd_vv_i32m1(vbsum, vbbias, vl), 2, vl);

            vint32m1_t vmix = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(vcur, w_cur, vl), __riscv_vmul_vx_i32m1(vnavg, edge_weight, vl), vl), vbavg, vl);
            vint32m1_t vmixed = __riscv_vdiv_vx_i32m1(vmix, 5, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vmixed, vcur, vl);
            vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdiff, 31, vl);
            vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vdiff, vsign, vl), vsign, vl);

            vbool32_t m_gt3 = __riscv_vmsgt_vx_i32m1_b32(vabs, 3, vl);
            vint32m1_t vavg2_sum = __riscv_vadd_vv_i32m1(vmixed, vcur, vl);
            vint32m1_t vavg2_sign = __riscv_vsra_vx_i32m1(vavg2_sum, 31, vl);
            vint32m1_t vavg2_bias = __riscv_vand_vx_i32m1(vavg2_sign, 1, vl);
            vint32m1_t vavg2 = __riscv_vsra_vx_i32m1(__riscv_vadd_vv_i32m1(vavg2_sum, vavg2_bias, vl), 1, vl);

            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vmixed, vavg2, m_gt3, vl);
            __riscv_vse32_v_i32m1(&dst[i][j], vout, vl);

            vbool32_t m_chg = __riscv_vmsne_vv_i32m1_b32(vout, vcur, vl);
            changed += (int)__riscv_vcpop_m_b32(m_chg, vl);

            j += (int)vl;
        }
    }

    return changed;
}
