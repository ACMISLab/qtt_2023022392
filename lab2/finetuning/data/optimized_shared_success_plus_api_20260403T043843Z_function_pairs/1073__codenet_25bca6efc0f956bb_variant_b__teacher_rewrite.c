/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1073
 * Dataset record id: teacher::codenet_25bca6efc0f956bb_variant_b::grounded_direct_v1
 * sample_id: codenet_25bca6efc0f956bb_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int relax_matrix_blocks(int *matrix, int rows, int cols, int max_iters, int threshold, int *workspace)
{
    if (!matrix || !workspace || rows <= 0 || cols <= 0 || max_iters <= 0) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int iter = 0;
    int changed = 1;

    while (changed && iter < max_iters) {
        changed = 0;

        for (int c = 0; c < cols; ++c) {
            workspace[c] = matrix[c];
            workspace[(rows - 1) * cols + c] = matrix[(rows - 1) * cols + c];
        }
        for (int r = 1; r < rows - 1; ++r) {
            workspace[r * cols] = matrix[r * cols];
            workspace[r * cols + cols - 1] = matrix[r * cols + cols - 1];
        }

        for (int r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            for (int c = 1; c < cols - 1; ++c) {
                int idx = base + c;
                long sum =
                    (long)matrix[idx - cols - 1] + matrix[idx - cols] + matrix[idx - cols + 1] +
                    matrix[idx - 1] + matrix[idx] + matrix[idx + 1] +
                    matrix[idx + cols - 1] + matrix[idx + cols] + matrix[idx + cols + 1];

                int avg = (int)(sum / 9);
                int cur = matrix[idx];
                int next = cur;

                if (cur + threshold < avg) {
                    next = cur + (avg - cur + 1) / 2;
                } else if (cur - threshold > avg) {
                    next = cur - (cur - avg + 1) / 2;
                }

                if (next != cur) {
                    changed = 1;
                }
                workspace[idx] = next;
            }
        }

        for (int br = 1; br < rows - 1; br += 4) {
            int r_end = br + 4;
            if (r_end > rows - 1) {
                r_end = rows - 1;
            }

            for (int bc = 1; bc < cols - 1; bc += 8) {
                int c_end = bc + 8;
                if (c_end > cols - 1) {
                    c_end = cols - 1;
                }

                for (int r = br; r < r_end; ++r) {
                    int base = r * cols;
                    for (int c = bc; c < c_end; ++c) {
                        matrix[base + c] = workspace[base + c];
                    }
                }
            }
        }

        ++iter;
    }

    return iter;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_matrix_blocks(int *matrix, int rows, int cols, int max_iters, int threshold, int *workspace)
{
    if (!matrix || !workspace || rows <= 0 || cols <= 0 || max_iters <= 0) {
        return 0;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int iter = 0;
    int changed = 1;

    while (changed && iter < max_iters) {
        changed = 0;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(matrix + c, vl);
            __riscv_vse32_v_i32m1(workspace + c, v, vl);

            int bottom_base = (rows - 1) * cols + c;
            v = __riscv_vle32_v_i32m1(matrix + bottom_base, vl);
            __riscv_vse32_v_i32m1(workspace + bottom_base, v, vl);
            c += (int)vl;
        }

        for (int r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            workspace[base] = matrix[base];
            workspace[base + cols - 1] = matrix[base + cols - 1];
        }

        for (int r = 1; r < rows - 1; ++r) {
            const int *row_up = matrix + (r - 1) * cols;
            const int *row_mid = matrix + r * cols;
            const int *row_dn = matrix + (r + 1) * cols;
            int *row_out = workspace + r * cols;

            for (int col = 1; col < cols - 1; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - col));
                const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);

                const vint32m1_t s0 = __riscv_vle32_v_i32m1(row_up + col - 1, vl);
                const vint32m1_t s1 = __riscv_vle32_v_i32m1(row_up + col, vl);
                const vint32m1_t s2 = __riscv_vle32_v_i32m1(row_up + col + 1, vl);
                const vint32m1_t s3 = __riscv_vle32_v_i32m1(row_mid + col - 1, vl);
                const vint32m1_t s4 = __riscv_vle32_v_i32m1(row_mid + col, vl);
                const vint32m1_t s5 = __riscv_vle32_v_i32m1(row_mid + col + 1, vl);
                const vint32m1_t s6 = __riscv_vle32_v_i32m1(row_dn + col - 1, vl);
                const vint32m1_t s7 = __riscv_vle32_v_i32m1(row_dn + col, vl);
                const vint32m1_t s8 = __riscv_vle32_v_i32m1(row_dn + col + 1, vl);

                vint64m2_t sum64 = __riscv_vwadd_vv_i64m2(s0, s1, vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwadd_vv_i64m2(s2, s3, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwadd_vv_i64m2(s4, s5, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwadd_vv_i64m2(s6, s7, vl), vl);
                sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwadd_vv_i64m2(s8, vzero32, vl), vl);

                const vint64m2_t vavg64 = __riscv_vdiv_vx_i64m2(sum64, 9, vl);
                const vint32m1_t vavg = __riscv_vnsra_wx_i32m1(vavg64, 0, vl);

                const vint32m1_t vcur = s4;
                vint32m1_t vnext = vcur;

                const vint32m1_t vcur_p = __riscv_vadd_vx_i32m1(vcur, threshold, vl);
                const vbool32_t m_up = __riscv_vmslt_vv_i32m1_b32(vcur_p, vavg, vl);
                const vint32m1_t vdiff_up = __riscv_vsub_vv_i32m1(vavg, vcur, vl);
                vint32m1_t vshift_up = __riscv_vadd_vx_i32m1(vdiff_up, 1, vl);
                vshift_up = __riscv_vsra_vx_i32m1(vshift_up, 1, vl);
                const vint32m1_t vnext_up = __riscv_vadd_vv_i32m1(vcur, vshift_up, vl);
                vnext = __riscv_vmerge_vvm_i32m1(vnext, vnext_up, m_up, vl);

                const vint32m1_t vcur_m = __riscv_vsub_vx_i32m1(vcur, threshold, vl);
                const vbool32_t m_down = __riscv_vmsgt_vv_i32m1_b32(vcur_m, vavg, vl);
                const vint32m1_t vdiff_down = __riscv_vsub_vv_i32m1(vcur, vavg, vl);
                vint32m1_t vshift_down = __riscv_vadd_vx_i32m1(vdiff_down, 1, vl);
                vshift_down = __riscv_vsra_vx_i32m1(vshift_down, 1, vl);
                const vint32m1_t vnext_down = __riscv_vsub_vv_i32m1(vcur, vshift_down, vl);
                vnext = __riscv_vmerge_vvm_i32m1(vnext, vnext_down, m_down, vl);

                const vbool32_t m_diff = __riscv_vmsne_vv_i32m1_b32(vnext, vcur, vl);
                if (__riscv_vcpop_m_b32(m_diff, vl) != 0) {
                    changed = 1;
                }

                __riscv_vse32_v_i32m1(row_out + col, vnext, vl);
                col += (int)vl;
            }
        }

        for (int r = 1; r < rows - 1; ++r) {
            int *dst = matrix + r * cols + 1;
            int *src = workspace + r * cols + 1;
            int remain = cols - 2;

            while (remain > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remain);
                vint32m1_t v = __riscv_vle32_v_i32m1(src, vl);
                __riscv_vse32_v_i32m1(dst, v, vl);
                src += vl;
                dst += vl;
                remain -= (int)vl;
            }
        }

        ++iter;
    }

    return iter;
}
