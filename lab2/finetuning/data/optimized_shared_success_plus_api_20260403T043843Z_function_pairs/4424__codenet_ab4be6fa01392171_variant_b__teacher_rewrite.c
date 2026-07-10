/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4424
 * Dataset record id: teacher::codenet_ab4be6fa01392171_variant_b::grounded_direct_v1
 * sample_id: codenet_ab4be6fa01392171_variant_b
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
void block_prime_density(const int *matrix, int rows, int cols, int block_h, int block_w, int *scores) {
    if (!matrix || !scores || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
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

            int prime_count = 0;
            for (int r = r0; r < r1; ++r) {
                const int *row_ptr = matrix + r * cols;
                for (int c = c0; c < c1; ++c) {
                    int x = row_ptr[c];
                    int is_prime = (x >= 2);

                    if (is_prime && (x % 2 == 0)) {
                        is_prime = (x == 2);
                    }

                    for (int d = 3; is_prime && (long long)d * d <= (long long)x; d += 2) {
                        if (x % d == 0) {
                            is_prime = 0;
                        }
                    }

                    prime_count += is_prime;
                }
            }

            scores[br * out_cols + bc] = prime_count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_prime_density(const int *matrix, int rows, int cols, int block_h, int block_w, int *scores)
{
    if (!matrix || !scores || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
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

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)(c1 - c0));
            vint32m1_t v_count = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int r = r0; r < r1; ++r) {
                const int *row_ptr = matrix + r * cols;
                int c = c0;

                while (c < c1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - c));
                    vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);

                    vbool32_t m_prime = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);

                    vint32m1_t v_and1 = __riscv_vand_vx_i32m1(vx, 1, vl);
                    vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(v_and1, 0, vl);
                    vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
                    vbool32_t m_odd_or_2 =
                        __riscv_vmor_mm_b32(__riscv_vmnot_m_b32(m_even, vl), m_eq2, vl);
                    m_prime = __riscv_vmand_mm_b32(m_prime, m_odd_or_2, vl);

                    for (int d = 3;; d += 2) {
                        long long d2 = (long long)d * (long long)d;
                        if (d2 > 2147483647LL) break;

                        vbool32_t m_ge_d2 = __riscv_vmsge_vx_i32m1_b32(vx, (int32_t)d2, vl);
                        vbool32_t m_active = __riscv_vmand_mm_b32(m_prime, m_ge_d2, vl);
                        if (__riscv_vcpop_m_b32(m_active, vl) == 0) break;

                        vint32m1_t v_rem = __riscv_vrem_vx_i32m1(vx, d, vl);
                        vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(v_rem, 0, vl);
                        vbool32_t m_comp = __riscv_vmand_mm_b32(m_active, m_rem0, vl);
                        m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_comp, vl), vl);
                    }

                    vint32m1_t v_flags = __riscv_vmv_v_x_i32m1(0, vl);
                    v_flags = __riscv_vmerge_vxm_i32m1(v_flags, 1, m_prime, vl);
                    v_count = __riscv_vadd_vv_i32m1(v_count, v_flags, vl);

                    c += (int)vl;
                }
            }

            vint32m1_t v_acc0 = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(v_count, v_acc0, vlmax);
            int32_t sum_lane[1];
            __riscv_vse32_v_i32m1(sum_lane, v_sum, 1);

            scores[br * out_cols + bc] = sum_lane[0];
        }
    }
}
