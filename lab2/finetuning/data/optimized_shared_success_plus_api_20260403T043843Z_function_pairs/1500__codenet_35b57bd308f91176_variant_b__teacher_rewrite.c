/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1500
 * Dataset record id: teacher::codenet_35b57bd308f91176_variant_b::grounded_direct_v1
 * sample_id: codenet_35b57bd308f91176_variant_b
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
long long count_budgeted_triplets_in_blocks(const int *mat, int rows, int cols, int stride, long long budget, int max_cell) {
    long long total = 0;
    if (!mat || rows < 3 || cols < 3 || stride < cols || max_cell < 0) {
        return 0;
    }

    for (int r = 0; r <= rows - 3; ++r) {
        for (int c = 0; c <= cols - 3; ++c) {
            int base = r * stride + c;
            for (int a = 0; a < 3; ++a) {
                long long s0 = mat[base + a];
                if (s0 > budget) {
                    continue;
                }
                if (budget - s0 > 2LL * max_cell) {
                    continue;
                }
                for (int b = 0; b < 3; ++b) {
                    long long s1 = s0 + mat[base + stride + b];
                    if (s1 > budget) {
                        continue;
                    }
                    if (budget - s1 > (long long)max_cell) {
                        continue;
                    }
                    for (int d = 0; d < 3; ++d) {
                        long long s2 = s1 + mat[base + 2 * stride + d];
                        if (s2 <= budget) {
                            total++;
                        }
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_budgeted_triplets_in_blocks(const int *mat, int rows, int cols, int stride, long long budget, int max_cell)
{
    long long total = 0;
    if (!mat || rows < 3 || cols < 3 || stride < cols || max_cell < 0) {
        return 0;
    }

    const int64_t bud = (int64_t)budget;
    const int64_t maxc = (int64_t)max_cell;
    const int64_t low0 = bud - 2LL * maxc;
    const int64_t low1 = bud - maxc;

    const int32_t *mat32 = (const int32_t *)mat;

    for (int r = 0; r <= rows - 3; ++r) {
        const int32_t *row0 = mat32 + r * stride;
        const int32_t *row1p = row0 + stride;
        const int32_t *row2p = row0 + 2 * stride;

        int c = 0;
        const int c_end = cols - 2; /* number of valid block start columns */
        while (c < c_end) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(c_end - c));

            vint64m1_t zeros = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t count_vec = zeros;

            for (int a = 0; a < 3; ++a) {
                vint32mf2_t s0_32 = __riscv_vle32_v_i32mf2(row0 + c + a, vl);
                vint64m1_t s0 = __riscv_vsext_vf2_i64m1(s0_32, vl);

                vbool64_t m0_le = __riscv_vmsle_vx_i64m1_b64(s0, bud, vl);
                vbool64_t m0_ge = __riscv_vmsge_vx_i64m1_b64(s0, low0, vl);
                vbool64_t m0 = __riscv_vmand_mm_b64(m0_le, m0_ge, vl);

                for (int b = 0; b < 3; ++b) {
                    vint32mf2_t v1_32 = __riscv_vle32_v_i32mf2(row1p + c + b, vl);
                    vint64m1_t v1 = __riscv_vsext_vf2_i64m1(v1_32, vl);

                    vint64m1_t s1 = __riscv_vadd_vv_i64m1(s0, v1, vl);

                    vbool64_t m1_le = __riscv_vmsle_vx_i64m1_b64(s1, bud, vl);
                    vbool64_t m1_ge = __riscv_vmsge_vx_i64m1_b64(s1, low1, vl);
                    vbool64_t m1 = __riscv_vmand_mm_b64(m0, m1_le, vl);
                    m1 = __riscv_vmand_mm_b64(m1, m1_ge, vl);

                    for (int d = 0; d < 3; ++d) {
                        vint32mf2_t v2_32 = __riscv_vle32_v_i32mf2(row2p + c + d, vl);
                        vint64m1_t v2 = __riscv_vsext_vf2_i64m1(v2_32, vl);

                        vint64m1_t s2 = __riscv_vadd_vv_i64m1(s1, v2, vl);

                        vbool64_t m2_le = __riscv_vmsle_vx_i64m1_b64(s2, bud, vl);
                        vbool64_t m2 = __riscv_vmand_mm_b64(m1, m2_le, vl);

                        vint64m1_t inc = __riscv_vmerge_vxm_i64m1(zeros, 1, m2, vl);
                        count_vec = __riscv_vadd_vv_i64m1(count_vec, inc, vl);
                    }
                }
            }

            vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(count_vec, zeros, vl);
            total += (long long)__riscv_vmv_x_s_i64m1_i64(red);

            c += (int)vl;
        }
    }

    return total;
}
