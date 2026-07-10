/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4531
 * Dataset record id: teacher::codenet_aefe3ee9c2649c28_variant_b::grounded_direct_v1
 * sample_id: codenet_aefe3ee9c2649c28_variant_b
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
void prime_neighbor_accumulate(const int *matrix, int rows, int cols, int max_diff, int *prime_table, int *out) {
    if (!matrix || !prime_table || !out || rows <= 0 || cols <= 0 || max_diff < 0) {
        return;
    }

    for (int i = 0; i <= max_diff; ++i) {
        prime_table[i] = 1;
    }
    prime_table[0] = 0;
    if (max_diff >= 1) {
        prime_table[1] = 0;
    }

    for (int i = 2; i * i <= max_diff; ++i) {
        if (prime_table[i]) {
            for (int j = i * i; j <= max_diff; j += i) {
                prime_table[j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int center = matrix[r * cols + c];
            int sum = 0;
            int count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                        continue;
                    }

                    int neighbor = matrix[nr * cols + nc];
                    int diff = neighbor - center;
                    if (diff < 0) {
                        diff = -diff;
                    }

                    if (diff <= max_diff && prime_table[diff]) {
                        sum += neighbor;
                        count += 1;
                    }
                }
            }

            out[r * cols + c] = (count > 0) ? (sum / count) : center;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighbor_accumulate(const int *matrix, int rows, int cols, int max_diff, int *prime_table, int *out)
{
    if (!matrix || !prime_table || !out || rows <= 0 || cols <= 0 || max_diff < 0) {
        return;
    }

    for (int i = 0; i <= max_diff; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_diff + 1 - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prime_table + i), ones, vl);
        i += (int)vl;
    }
    prime_table[0] = 0;
    if (max_diff >= 1) {
        prime_table[1] = 0;
    }
    for (int i = 2; i * i <= max_diff; ++i) {
        if (!prime_table[i]) continue;

        int j = i * i;
        ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
        while (j <= max_diff) {
            int count = (max_diff - j) / i + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(prime_table + j), byte_stride, vzero, vl);
            j += (int)vl * i;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int center = matrix[r * cols + c];
                int sum = 0;
                int count = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                            continue;
                        }
                        int neighbor = matrix[nr * cols + nc];
                        int diff = neighbor - center;
                        if (diff < 0) {
                            diff = -diff;
                        }
                        if (diff <= max_diff && prime_table[diff]) {
                            sum += neighbor;
                            count += 1;
                        }
                    }
                }
                out[r * cols + c] = (count > 0) ? (sum / count) : center;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int center = matrix[r * cols + c];
                int sum = 0;
                int count = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if (nr < 0 || nr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                            continue;
                        }
                        int neighbor = matrix[nr * cols + nc];
                        int diff = neighbor - center;
                        if (diff < 0) {
                            diff = -diff;
                        }
                        if (diff <= max_diff && prime_table[diff]) {
                            sum += neighbor;
                            count += 1;
                        }
                    }
                }
                out[r * cols + c] = (count > 0) ? (sum / count) : center;
            }
            continue;
        }

        {
            int c = 0;
            int center = matrix[r * cols + c];
            int sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                        continue;
                    }
                    int neighbor = matrix[nr * cols + nc];
                    int diff = neighbor - center;
                    if (diff < 0) {
                        diff = -diff;
                    }
                    if (diff <= max_diff && prime_table[diff]) {
                        sum += neighbor;
                        count += 1;
                    }
                }
            }
            out[r * cols + c] = (count > 0) ? (sum / count) : center;
        }

        {
            int c = cols - 1;
            int center = matrix[r * cols + c];
            int sum = 0;
            int count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols || (dr == 0 && dc == 0)) {
                        continue;
                    }
                    int neighbor = matrix[nr * cols + nc];
                    int diff = neighbor - center;
                    if (diff < 0) {
                        diff = -diff;
                    }
                    if (diff <= max_diff && prime_table[diff]) {
                        sum += neighbor;
                        count += 1;
                    }
                }
            }
            out[r * cols + c] = (count > 0) ? (sum / count) : center;
        }

        const int *row_up = matrix + (r - 1) * cols;
        const int *row_mid = matrix + r * cols;
        const int *row_dn = matrix + (r + 1) * cols;
        int *out_row = out + r * cols;

        for (int c = 1; c < cols - 1;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v_up_l = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c - 1), vl);
            vint32m1_t v_up   = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
            vint32m1_t v_up_r = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c + 1), vl);

            vint32m1_t v_mid_l = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c - 1), vl);
            vint32m1_t v_mid   = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c), vl);
            vint32m1_t v_mid_r = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c + 1), vl);

            vint32m1_t v_dn_l = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c - 1), vl);
            vint32m1_t v_dn   = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl);
            vint32m1_t v_dn_r = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c + 1), vl);

            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v_sum = v_zero;
            vint32m1_t v_count = v_zero;

            {
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v_up_l, v_mid, vl);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(v_zero, vdiff, vl);
                vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vdiff, max_diff, vl);
                vint32m1_t vclamp = __riscv_vmin_vx_i32m1(vdiff, max_diff, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsll_vx_i32m1(vclamp, 2, vl));
                vint32m1_t vp = __riscv_vluxei32_v_i32m1((const int32_t *)prime_table, vidx, vl);
                vbool32_t m_p = __riscv_vmsne_vx_i32m1_b32(vp, 0, vl);
                vbool32_t m = __riscv_vmand_mm_b32(m_le, m_p, vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m, v_sum, v_up_l, vl);
                v_count = __riscv_vadd_vx_i32m1_m(m, v_count, 1, vl);
            }
            {
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v_up, v_mid, vl);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(v_zero, vdiff, vl);
                vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vdiff, max_diff, vl);
                vint32m1_t vclamp = __riscv_vmin_vx_i32m1(vdiff, max_diff, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsll_vx_i32m1(vclamp, 2, vl));
                vint32m1_t vp = __riscv_vluxei32_v_i32m1((const int32_t *)prime_table, vidx, vl);
                vbool32_t m_p = __riscv_vmsne_vx_i32m1_b32(vp, 0, vl);
                vbool32_t m = __riscv_vmand_mm_b32(m_le, m_p, vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m, v_sum, v_up, vl);
                v_count = __riscv_vadd_vx_i32m1_m(m, v_count, 1, vl);
            }
            {
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v_up_r, v_mid, vl);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(v_zero, vdiff, vl);
                vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vdiff, max_diff, vl);
                vint32m1_t vclamp = __riscv_vmin_vx_i32m1(vdiff, max_diff, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsll_vx_i32m1(vclamp, 2, vl));
                vint32m1_t vp = __riscv_vluxei32_v_i32m1((const int32_t *)prime_table, vidx, vl);
                vbool32_t m_p = __riscv_vmsne_vx_i32m1_b32(vp, 0, vl);
                vbool32_t m = __riscv_vmand_mm_b32(m_le, m_p, vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m, v_sum, v_up_r, vl);
                v_count = __riscv_vadd_vx_i32m1_m(m, v_count, 1, vl);
            }
            {
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v_mid_l, v_mid, vl);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(v_zero, vdiff, vl);
                vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vdiff, max_diff, vl);
                vint32m1_t vclamp = __riscv_vmin_vx_i32m1(vdiff, max_diff, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsll_vx_i32m1(vclamp, 2, vl));
                vint32m1_t vp = __riscv_vluxei32_v_i32m1((const int32_t *)prime_table, vidx, vl);
                vbool32_t m_p = __riscv_vmsne_vx_i32m1_b32(vp, 0, vl);
                vbool32_t m = __riscv_vmand_mm_b32(m_le, m_p, vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m, v_sum, v_mid_l, vl);
                v_count = __riscv_vadd_vx_i32m1_m(m, v_count, 1, vl);
            }
            {
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v_mid_r, v_mid, vl);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(v_zero, vdiff, vl);
                vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vdiff, max_diff, vl);
                vint32m1_t vclamp = __riscv_vmin_vx_i32m1(vdiff, max_diff, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsll_vx_i32m1(vclamp, 2, vl));
                vint32m1_t vp = __riscv_vluxei32_v_i32m1((const int32_t *)prime_table, vidx, vl);
                vbool32_t m_p = __riscv_vmsne_vx_i32m1_b32(vp, 0, vl);
                vbool32_t m = __riscv_vmand_mm_b32(m_le, m_p, vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m, v_sum, v_mid_r, vl);
                v_count = __riscv_vadd_vx_i32m1_m(m, v_count, 1, vl);
            }
            {
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v_dn_l, v_mid, vl);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(v_zero, vdiff, vl);
                vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vdiff, max_diff, vl);
                vint32m1_t vclamp = __riscv_vmin_vx_i32m1(vdiff, max_diff, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsll_vx_i32m1(vclamp, 2, vl));
                vint32m1_t vp = __riscv_vluxei32_v_i32m1((const int32_t *)prime_table, vidx, vl);
                vbool32_t m_p = __riscv_vmsne_vx_i32m1_b32(vp, 0, vl);
                vbool32_t m = __riscv_vmand_mm_b32(m_le, m_p, vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m, v_sum, v_dn_l, vl);
                v_count = __riscv_vadd_vx_i32m1_m(m, v_count, 1, vl);
            }
            {
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v_dn, v_mid, vl);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(v_zero, vdiff, vl);
                vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vdiff, max_diff, vl);
                vint32m1_t vclamp = __riscv_vmin_vx_i32m1(vdiff, max_diff, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsll_vx_i32m1(vclamp, 2, vl));
                vint32m1_t vp = __riscv_vluxei32_v_i32m1((const int32_t *)prime_table, vidx, vl);
                vbool32_t m_p = __riscv_vmsne_vx_i32m1_b32(vp, 0, vl);
                vbool32_t m = __riscv_vmand_mm_b32(m_le, m_p, vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m, v_sum, v_dn, vl);
                v_count = __riscv_vadd_vx_i32m1_m(m, v_count, 1, vl);
            }
            {
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v_dn_r, v_mid, vl);
                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(v_zero, vdiff, vl);
                vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vdiff, max_diff, vl);
                vint32m1_t vclamp = __riscv_vmin_vx_i32m1(vdiff, max_diff, vl);
                vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsll_vx_i32m1(vclamp, 2, vl));
                vint32m1_t vp = __riscv_vluxei32_v_i32m1((const int32_t *)prime_table, vidx, vl);
                vbool32_t m_p = __riscv_vmsne_vx_i32m1_b32(vp, 0, vl);
                vbool32_t m = __riscv_vmand_mm_b32(m_le, m_p, vl);
                v_sum = __riscv_vadd_vv_i32m1_m(m, v_sum, v_dn_r, vl);
                v_count = __riscv_vadd_vx_i32m1_m(m, v_count, 1, vl);
            }

            vbool32_t m_has = __riscv_vmsne_vx_i32m1_b32(v_count, 0, vl);
            vint32m1_t v_count_safe = __riscv_vmax_vx_i32m1(v_count, 1, vl);
            vint32m1_t v_avg = __riscv_vdiv_vv_i32m1(v_sum, v_count_safe, vl);
            vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v_mid, v_avg, m_has, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), v_out, vl);

            c += (int)vl;
        }
    }
}
