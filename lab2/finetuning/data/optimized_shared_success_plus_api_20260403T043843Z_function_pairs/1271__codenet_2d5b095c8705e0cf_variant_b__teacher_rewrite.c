/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1271
 * Dataset record id: teacher::codenet_2d5b095c8705e0cf_variant_b::grounded_direct_v1
 * sample_id: codenet_2d5b095c8705e0cf_variant_b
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
int block_prime_sum_matrix(const int *matrix, int rows, int cols, int block_h, int block_w, int *block_sums) {
    if (!matrix || !block_sums || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_rows = (rows + block_h - 1) / block_h;
    int out_cols = (cols + block_w - 1) / block_w;

    for (int br = 0; br < out_rows; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) r1 = rows;

        for (int bc = 0; bc < out_cols; ++bc) {
            int c0 = bc * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) c1 = cols;

            int sum = 0;
            for (int r = r0; r < r1; ++r) {
                const int *row_ptr = matrix + r * cols;
                for (int c = c0; c < c1; ++c) {
                    int v = row_ptr[c];
                    int is_prime = 1;

                    if (v < 2) {
                        is_prime = 0;
                    } else if (v != 2 && (v % 2 == 0)) {
                        is_prime = 0;
                    } else if (v > 2) {
                        for (int d = 3; d <= v / d; d += 2) {
                            if (v % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }

                    if (is_prime) {
                        sum += v;
                    }
                }
            }

            block_sums[br * out_cols + bc] = sum;
        }
    }

    return out_rows * out_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_prime_sum_matrix(const int *matrix, int rows, int cols, int block_h, int block_w, int *block_sums)
{
    if (!matrix || !block_sums || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int out_rows = (rows + block_h - 1) / block_h;
    int out_cols = (cols + block_w - 1) / block_w;

    for (int br = 0; br < out_rows; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int bc = 0; bc < out_cols; ++bc) {
            int c0 = bc * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }

            const int width = c1 - c0;
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vacc = vzero32;

            for (int r = r0; r < r1; ++r) {
                const int *row_ptr = matrix + r * cols + c0;

                for (int off = 0; off < width; off += (int)vlmax) {
                    const int remaining = width - off;
                    vint32m1_t vx;

                    if (remaining >= (int)vlmax) {
                        vx = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + off), vlmax);
                    } else {
                        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
                        vx = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_ptr + off), vlmax);
                        vx = __riscv_vmerge_vvm_i32m1(vzero32, vx, m, vlmax);
                    }

                    vbool32_t m_prime = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vlmax);

                    const vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vlmax);
                    const vint32m1_t vlsb = __riscv_vand_vx_i32m1(vx, 1, vlmax);
                    const vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vlmax);
                    const vbool32_t m_even_gt2 =
                        __riscv_vmand_mm_b32(m_even, __riscv_vmnot_m_b32(m_eq2, vlmax), vlmax);
                    const vbool32_t m_composite = __riscv_vmand_mm_b32(m_prime, m_even_gt2, vlmax);
                    m_prime =
                        __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_composite, vlmax), vlmax);

                    for (int d = 3;; d += 2) {
                        const int64_t dd64 = (int64_t)d * (int64_t)d;
                        if (dd64 > 0x7fffffffLL) {
                            break;
                        }

                        const int32_t dd = (int32_t)dd64;
                        const vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vx, dd, vlmax);
                        const vbool32_t m_need = __riscv_vmand_mm_b32(m_prime, m_ge, vlmax);
                        if (__riscv_vcpop_m_b32(m_need, vlmax) == 0) {
                            break;
                        }

                        const vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vlmax);
                        const vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vlmax);
                        const vbool32_t m_hit = __riscv_vmand_mm_b32(m_need, m_div0, vlmax);
                        m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_hit, vlmax), vlmax);
                    }

                    const vint32m1_t vprime_vals = __riscv_vmerge_vvm_i32m1(vzero32, vx, m_prime, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vprime_vals, vlmax);
                }
            }

            const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero32, vlmax);
            int32_t sum = 0;
            __riscv_vse32_v_i32m1(&sum, vred, 1);
            block_sums[br * out_cols + bc] = (int)sum;
        }
    }

    return out_rows * out_cols;
}
