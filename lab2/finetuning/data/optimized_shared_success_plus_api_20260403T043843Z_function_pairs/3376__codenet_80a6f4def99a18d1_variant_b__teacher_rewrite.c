/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3376
 * Dataset record id: teacher::codenet_80a6f4def99a18d1_variant_b::grounded_direct_v1
 * sample_id: codenet_80a6f4def99a18d1_variant_b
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
int count_strict_blocks_under_limit(const int *matrix, int rows, int cols, int block_h, int block_w, int sum_limit) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;
    if (block_h > rows || block_w > cols || sum_limit < 0) return 0;

    int total = 0;
    for (int r0 = 0; r0 <= rows - block_h; ++r0) {
        for (int c0 = 0; c0 <= cols - block_w; ++c0) {
            int sum = 0;
            int last = -1;
            int ok = 1;

            for (int r = 0; r < block_h && ok; ++r) {
                int base = (r0 + r) * cols + c0;
                for (int c = 0; c < block_w; ++c) {
                    int v = matrix[base + c];
                    if (v < 0 || v > 9) {
                        ok = 0;
                        break;
                    }
                    if (v <= last || last >= 9) {
                        ok = 0;
                        break;
                    }
                    sum += v;
                    if (sum > sum_limit) {
                        ok = 0;
                        break;
                    }
                    last = v;
                }
            }

            if (ok) ++total;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_blocks_under_limit(const int *matrix, int rows, int cols, int block_h, int block_w, int sum_limit)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols || sum_limit < 0) {
        return 0;
    }

    long long block_len = (long long)block_h * (long long)block_w;
    if (block_len > 10) {
        return 0;
    }

    int total = 0;
    const int max_r0 = rows - block_h;
    const int max_c0 = cols - block_w;

    for (int r0 = 0; r0 <= max_r0; ++r0) {
        for (int c0 = 0; c0 <= max_c0; ++c0) {
            int ok = 1;
            int prev_last = -1;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int r = 0; r < block_h && ok; ++r) {
                const int32_t *row = (const int32_t *)matrix + (r0 + r) * cols + c0;
                int c = 0;

                while (c < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row + c, vl);

                    vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(v, 0, vl);
                    vbool32_t m_le9 = __riscv_vmsle_vx_i32m1_b32(v, 9, vl);
                    vbool32_t m_range = __riscv_vmand_mm_b32(m_ge0, m_le9, vl);

                    vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(v, prev_last, vl);
                    vbool32_t m_strict = __riscv_vmsgt_vv_i32m1_b32(v, vprev, vl);

                    vbool32_t m_ok = __riscv_vmand_mm_b32(m_range, m_strict, vl);
                    vbool32_t m_bad = __riscv_vmnot_m_b32(m_ok, vl);
                    if (__riscv_vcpop_m_b32(m_bad, vl) != 0) {
                        ok = 0;
                        break;
                    }

                    vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
                    vsum = __riscv_vadd_vv_i64m2(vsum, v64, vl);

                    vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(v, vl - 1, vl);
                    prev_last = __riscv_vmv_x_s_i32m1_i32(vlast);

                    c += (int)vl;
                }
            }

            if (ok) {
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
                long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

                if (sum <= (long long)sum_limit) {
                    ++total;
                }
            }
        }
    }

    return total;
}
