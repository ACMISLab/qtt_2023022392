/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3020
 * Dataset record id: teacher::codenet_6fe95d804ad085f6_variant_b::grounded_direct_v1
 * sample_id: codenet_6fe95d804ad085f6_variant_b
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
int count_target_band_paths_sorted_rows(int rows, int cols, const int matrix[rows][cols], int target, int max_step) {
    if (rows < 4 || cols <= 0 || max_step < 0) {
        return 0;
    }

    int matches = 0;
    for (int r = 0; r <= rows - 4; ++r) {
        const int *row0 = matrix[r];
        const int *row1 = matrix[r + 1];
        const int *row2 = matrix[r + 2];
        const int *row3 = matrix[r + 3];

        for (int c0 = 0; c0 < cols; ++c0) {
            long long s0 = row0[c0];
            if (s0 > (long long)target) {
                break;
            }

            int c1_end = c0 + max_step;
            if (c1_end >= cols) c1_end = cols - 1;
            for (int c1 = c0; c1 <= c1_end; ++c1) {
                long long s1 = s0 + row1[c1];
                if (s1 > (long long)target) {
                    break;
                }

                int c2_end = c1 + max_step;
                if (c2_end >= cols) c2_end = cols - 1;
                for (int c2 = c1; c2 <= c2_end; ++c2) {
                    long long s2 = s1 + row2[c2];
                    if (s2 > (long long)target) {
                        break;
                    }

                    int c3_end = c2 + max_step;
                    if (c3_end >= cols) c3_end = cols - 1;
                    for (int c3 = c2; c3 <= c3_end; ++c3) {
                        long long total = s2 + row3[c3];
                        if (total == (long long)target) {
                            ++matches;
                        } else if (total > (long long)target) {
                            break;
                        }
                    }
                }
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_band_paths_sorted_rows(int rows, int cols, const int matrix[rows][cols], int target, int max_step)
{
    if (rows < 4 || cols <= 0 || max_step < 0) {
        return 0;
    }

    const long long target_ll = (long long)target;
    int matches = 0;

    for (int r = 0; r <= rows - 4; ++r) {
        const int *row0 = matrix[r];
        const int *row1 = matrix[r + 1];
        const int *row2 = matrix[r + 2];
        const int *row3 = matrix[r + 3];

        for (int c0 = 0; c0 < cols; ++c0) {
            long long s0 = (long long)row0[c0];
            if (s0 > target_ll) {
                break;
            }

            int c1_end = c0 + max_step;
            if (c1_end >= cols) c1_end = cols - 1;

            for (int c1 = c0; c1 <= c1_end; ++c1) {
                long long s1 = s0 + (long long)row1[c1];
                if (s1 > target_ll) {
                    break;
                }

                int c2_end = c1 + max_step;
                if (c2_end >= cols) c2_end = cols - 1;

                for (int c2 = c1; c2 <= c2_end; ++c2) {
                    long long s2 = s1 + (long long)row2[c2];
                    if (s2 > target_ll) {
                        break;
                    }

                    int c3_end = c2 + max_step;
                    if (c3_end >= cols) c3_end = cols - 1;

                    long long need_ll = target_ll - s2;
                    if (need_ll > (long long)INT32_MAX) {
                        continue;
                    }

                    const int32_t need = (int32_t)need_ll;
                    const int32_t *p = (const int32_t *)(row3 + c2);
                    const int len = c3_end - c2 + 1;

                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
                    vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0u, vlmax);

                    int idx = 0;
                    while (idx < len) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - idx));
                        vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vl);

                        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, need, vl);
                        long first_gt = __riscv_vfirst_m_b32(m_gt, vl);

                        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(v, need, vl);
                        if (first_gt < 0) {
                            vcnt = __riscv_vadd_vx_u32m1_m(m_eq, vcnt, 1u, vl);
                            idx += (int)vl;
                            continue;
                        }

                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        vbool32_t m_pre = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)first_gt, vl);
                        vbool32_t m_eq_pre = __riscv_vmand_mm_b32(m_eq, m_pre, vl);
                        vcnt = __riscv_vadd_vx_u32m1_m(m_eq_pre, vcnt, 1u, vl);
                        break;
                    }

                    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, 1);
                    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt, vzero, vlmax);
                    matches += (int)__riscv_vmv_x_s_u32m1_u32(vsum);
                }
            }
        }
    }

    return matches;
}
