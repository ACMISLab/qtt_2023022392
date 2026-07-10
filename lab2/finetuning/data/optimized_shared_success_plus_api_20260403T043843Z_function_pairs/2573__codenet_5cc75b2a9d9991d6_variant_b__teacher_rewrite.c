/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2573
 * Dataset record id: teacher::codenet_5cc75b2a9d9991d6_variant_b::grounded_direct_v1
 * sample_id: codenet_5cc75b2a9d9991d6_variant_b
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
int build_neighborhood_match_map(const int *matrix, int rows, int cols, int target, int *out_map) {
    if (matrix == 0 || out_map == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int active_cells = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int neighborhood_sum = 0;
            int neighborhood_count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    neighborhood_sum += matrix[rr * cols + cc];
                    neighborhood_count++;
                }
            }

            int neighborhood_avg = neighborhood_sum / (neighborhood_count > 0 ? neighborhood_count : 1);
            int ways = 0;
            for (int i = 0; i < 10; ++i) {
                for (int j = 0; j < 10; ++j) {
                    for (int k = 0; k < 10; ++k) {
                        int residual = target - i - j - k;
                        if (residual >= neighborhood_avg - 2 && residual <= neighborhood_avg + 2) {
                            ways++;
                        }
                    }
                }
            }

            out_map[r * cols + c] = ways;
            if (ways > 0) {
                active_cells++;
            }
        }
    }

    return active_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_neighborhood_match_map(const int *matrix, int rows, int cols, int target, int *out_map)
{
    if (matrix == 0 || out_map == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }
    static const int sum_prefix[28] = {
        1, 4, 10, 20, 35, 56, 84, 120, 165, 220, 283, 352, 425, 500,
        575, 648, 717, 780, 835, 880, 916, 944, 965, 980, 990, 996,
        999, 1000
    };

    int active_cells = 0;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int neighborhood_sum = 0;
                int neighborhood_count = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        neighborhood_sum += matrix[rr * cols + cc];
                        neighborhood_count++;
                    }
                }

                int neighborhood_avg = neighborhood_sum / (neighborhood_count > 0 ? neighborhood_count : 1);
                int lo = target - neighborhood_avg - 2;
                int hi = target - neighborhood_avg + 2;
                int ways = 0;

                if (!(hi < 0 || lo > 27)) {
                    if (lo < 0) lo = 0;
                    if (hi > 27) hi = 27;
                    ways = sum_prefix[hi] - ((lo > 0) ? sum_prefix[lo - 1] : 0);
                }

                out_map[r * cols + c] = ways;
                if (ways > 0) {
                    active_cells++;
                }
            }
        }
        return active_cells;
    }

    for (int c = 0; c < cols; ++c) {
        int neighborhood_sum = 0;
        int neighborhood_count = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = dr;
            if (rr < 0 || rr >= rows) continue;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) continue;
                neighborhood_sum += matrix[rr * cols + cc];
                neighborhood_count++;
            }
        }
        int neighborhood_avg = neighborhood_sum / (neighborhood_count > 0 ? neighborhood_count : 1);
        int lo = target - neighborhood_avg - 2;
        int hi = target - neighborhood_avg + 2;
        int ways = 0;
        if (!(hi < 0 || lo > 27)) {
            if (lo < 0) lo = 0;
            if (hi > 27) hi = 27;
            ways = sum_prefix[hi] - ((lo > 0) ? sum_prefix[lo - 1] : 0);
        }
        out_map[c] = ways;
        if (ways > 0) active_cells++;
    }

    for (int c = 0; c < cols; ++c) {
        int r = rows - 1;
        int neighborhood_sum = 0;
        int neighborhood_count = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) continue;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) continue;
                neighborhood_sum += matrix[rr * cols + cc];
                neighborhood_count++;
            }
        }
        int neighborhood_avg = neighborhood_sum / (neighborhood_count > 0 ? neighborhood_count : 1);
        int lo = target - neighborhood_avg - 2;
        int hi = target - neighborhood_avg + 2;
        int ways = 0;
        if (!(hi < 0 || lo > 27)) {
            if (lo < 0) lo = 0;
            if (hi > 27) hi = 27;
            ways = sum_prefix[hi] - ((lo > 0) ? sum_prefix[lo - 1] : 0);
        }
        out_map[r * cols + c] = ways;
        if (ways > 0) active_cells++;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int c0 = 0;
        int neighborhood_sum0 = 0;
        int neighborhood_count0 = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) continue;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c0 + dc;
                if (cc < 0 || cc >= cols) continue;
                neighborhood_sum0 += matrix[rr * cols + cc];
                neighborhood_count0++;
            }
        }
        int neighborhood_avg0 = neighborhood_sum0 / (neighborhood_count0 > 0 ? neighborhood_count0 : 1);
        int lo0 = target - neighborhood_avg0 - 2;
        int hi0 = target - neighborhood_avg0 + 2;
        int ways0 = 0;
        if (!(hi0 < 0 || lo0 > 27)) {
            if (lo0 < 0) lo0 = 0;
            if (hi0 > 27) hi0 = 27;
            ways0 = sum_prefix[hi0] - ((lo0 > 0) ? sum_prefix[lo0 - 1] : 0);
        }
        out_map[r * cols + c0] = ways0;
        if (ways0 > 0) active_cells++;

        int c1 = cols - 1;
        int neighborhood_sum1 = 0;
        int neighborhood_count1 = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) continue;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c1 + dc;
                if (cc < 0 || cc >= cols) continue;
                neighborhood_sum1 += matrix[rr * cols + cc];
                neighborhood_count1++;
            }
        }
        int neighborhood_avg1 = neighborhood_sum1 / (neighborhood_count1 > 0 ? neighborhood_count1 : 1);
        int lo1 = target - neighborhood_avg1 - 2;
        int hi1 = target - neighborhood_avg1 + 2;
        int ways1 = 0;
        if (!(hi1 < 0 || lo1 > 27)) {
            if (lo1 < 0) lo1 = 0;
            if (hi1 > 27) hi1 = 27;
            ways1 = sum_prefix[hi1] - ((lo1 > 0) ? sum_prefix[lo1 - 1] : 0);
        }
        out_map[r * cols + c1] = ways1;
        if (ways1 > 0) active_cells++;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_above = matrix + (r - 1) * cols;
        const int *row_mid = matrix + r * cols;
        const int *row_below = matrix + (r + 1) * cols;
        int *out_row = out_map + r * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t v0 = __riscv_vle32_v_i32m1(row_above + (c - 1), vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1(row_above + c, vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1(row_above + (c + 1), vl);
            vint32m1_t v3 = __riscv_vle32_v_i32m1(row_mid + (c - 1), vl);
            vint32m1_t v4 = __riscv_vle32_v_i32m1(row_mid + c, vl);
            vint32m1_t v5 = __riscv_vle32_v_i32m1(row_mid + (c + 1), vl);
            vint32m1_t v6 = __riscv_vle32_v_i32m1(row_below + (c - 1), vl);
            vint32m1_t v7 = __riscv_vle32_v_i32m1(row_below + c, vl);
            vint32m1_t v8 = __riscv_vle32_v_i32m1(row_below + (c + 1), vl);

            sum = __riscv_vadd_vv_i32m1(sum, v0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v3, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v4, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v5, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v6, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v7, vl);
            sum = __riscv_vadd_vv_i32m1(sum, v8, vl);
            const vint32m1_t vavg = __riscv_vdiv_vx_i32m1(sum, 9, vl);
            const vint32m1_t vlo = __riscv_vrsub_vx_i32m1(vavg, target - 2, vl);
            const vint32m1_t vhi = __riscv_vrsub_vx_i32m1(vavg, target + 2, vl);

            vbool32_t m_overlap =
                __riscv_vmand_mm_b32(__riscv_vmsge_vx_i32m1_b32(vhi, 0, vl),
                                     __riscv_vmsle_vx_i32m1_b32(vlo, 27, vl),
                                     vl);

            const vint32m1_t vhi_cl =
                __riscv_vmax_vx_i32m1(__riscv_vmin_vx_i32m1(vhi, 27, vl), 0, vl);
            const vint32m1_t vlo_cl =
                __riscv_vmin_vx_i32m1(__riscv_vmax_vx_i32m1(vlo, 0, vl), 27, vl);

            const vuint32m1_t off_hi =
                __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmul_vx_i32m1(vhi_cl, 4, vl));
            const vint32m1_t vph = __riscv_vluxei32_v_i32m1((const int32_t *)sum_prefix, off_hi, vl);

            vbool32_t m_lo_gt0 = __riscv_vmsgt_vx_i32m1_b32(vlo_cl, 0, vl);
            vint32m1_t vlo_m1 = __riscv_vsub_vx_i32m1(vlo_cl, 1, vl);
            vint32m1_t vlo_m1_safe = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vlo_m1, m_lo_gt0, vl);
            const vuint32m1_t off_lo =
                __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vmul_vx_i32m1(vlo_m1_safe, 4, vl));
            vint32m1_t vpl = __riscv_vluxei32_v_i32m1((const int32_t *)sum_prefix, off_lo, vl);
            vpl = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vpl, m_lo_gt0, vl);

            vint32m1_t vways = __riscv_vsub_vv_i32m1(vph, vpl, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vways = __riscv_vmerge_vvm_i32m1(vzero, vways, m_overlap, vl);
            __riscv_vse32_v_i32m1(out_row + c, vways, vl);

            active_cells += (int)__riscv_vcpop_m_b32(__riscv_vmsgt_vx_i32m1_b32(vways, 0, vl), vl);

            c += (int)vl;
        }
    }

    return active_cells;
}
