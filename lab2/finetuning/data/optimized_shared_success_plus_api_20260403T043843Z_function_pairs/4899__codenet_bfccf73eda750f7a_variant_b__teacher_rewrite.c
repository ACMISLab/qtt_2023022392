/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4899
 * Dataset record id: teacher::codenet_bfccf73eda750f7a_variant_b::grounded_direct_v1
 * sample_id: codenet_bfccf73eda750f7a_variant_b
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
int has_pythagorean_block(const int *matrix, int rows, int cols, int stride) {
    for (int r = 0; r + 1 < rows; ++r) {
        for (int c = 0; c + 1 < cols; ++c) {
            int block[4];
            block[0] = matrix[r * stride + c];
            block[1] = matrix[r * stride + (c + 1)];
            block[2] = matrix[(r + 1) * stride + c];
            block[3] = matrix[(r + 1) * stride + (c + 1)];

            for (int i = 0; i < 4; ++i) {
                for (int j = i + 1; j < 4; ++j) {
                    for (int k = 0; k < 4; ++k) {
                        if (k == i || k == j) {
                            continue;
                        }
                        long long a = block[i];
                        long long b = block[j];
                        long long h = block[k];
                        if (a <= 0 || b <= 0 || h <= 0) {
                            continue;
                        }
                        if (a * a + b * b == h * h) {
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_pythagorean_block(const int *matrix, int rows, int cols, int stride)
{
    for (int r = 0; r + 1 < rows; ++r) {
        const int *row0 = matrix + r * stride;
        const int *row1 = matrix + (r + 1) * stride;
        int c = 0;
        int count = cols - 1;

        while (c < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - c));

            vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            vint32m1_t v3 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);

            vbool32_t p0 = __riscv_vmsgt_vx_i32m1_b32(v0, 0, vl);
            vbool32_t p1 = __riscv_vmsgt_vx_i32m1_b32(v1, 0, vl);
            vbool32_t p2 = __riscv_vmsgt_vx_i32m1_b32(v2, 0, vl);
            vbool32_t p3 = __riscv_vmsgt_vx_i32m1_b32(v3, 0, vl);

            vint64m2_t sq0 = __riscv_vwmul_vv_i64m2(v0, v0, vl);
            vint64m2_t sq1 = __riscv_vwmul_vv_i64m2(v1, v1, vl);
            vint64m2_t sq2 = __riscv_vwmul_vv_i64m2(v2, v2, vl);
            vint64m2_t sq3 = __riscv_vwmul_vv_i64m2(v3, v3, vl);

            vint64m2_t s01 = __riscv_vadd_vv_i64m2(sq0, sq1, vl);
            vint64m2_t s02 = __riscv_vadd_vv_i64m2(sq0, sq2, vl);
            vint64m2_t s03 = __riscv_vadd_vv_i64m2(sq0, sq3, vl);
            vint64m2_t s12 = __riscv_vadd_vv_i64m2(sq1, sq2, vl);
            vint64m2_t s13 = __riscv_vadd_vv_i64m2(sq1, sq3, vl);
            vint64m2_t s23 = __riscv_vadd_vv_i64m2(sq2, sq3, vl);

            vbool32_t any = __riscv_vmseq_vv_i64m2_b32(s01, sq2, vl);
            any = __riscv_vmand_mm_b32(any, p0, vl);
            any = __riscv_vmand_mm_b32(any, p1, vl);
            any = __riscv_vmand_mm_b32(any, p2, vl);

            vbool32_t m = __riscv_vmseq_vv_i64m2_b32(s01, sq3, vl);
            m = __riscv_vmand_mm_b32(m, p0, vl);
            m = __riscv_vmand_mm_b32(m, p1, vl);
            m = __riscv_vmand_mm_b32(m, p3, vl);
            any = __riscv_vmor_mm_b32(any, m, vl);

            m = __riscv_vmseq_vv_i64m2_b32(s02, sq1, vl);
            m = __riscv_vmand_mm_b32(m, p0, vl);
            m = __riscv_vmand_mm_b32(m, p2, vl);
            m = __riscv_vmand_mm_b32(m, p1, vl);
            any = __riscv_vmor_mm_b32(any, m, vl);

            m = __riscv_vmseq_vv_i64m2_b32(s02, sq3, vl);
            m = __riscv_vmand_mm_b32(m, p0, vl);
            m = __riscv_vmand_mm_b32(m, p2, vl);
            m = __riscv_vmand_mm_b32(m, p3, vl);
            any = __riscv_vmor_mm_b32(any, m, vl);

            m = __riscv_vmseq_vv_i64m2_b32(s03, sq1, vl);
            m = __riscv_vmand_mm_b32(m, p0, vl);
            m = __riscv_vmand_mm_b32(m, p3, vl);
            m = __riscv_vmand_mm_b32(m, p1, vl);
            any = __riscv_vmor_mm_b32(any, m, vl);

            m = __riscv_vmseq_vv_i64m2_b32(s03, sq2, vl);
            m = __riscv_vmand_mm_b32(m, p0, vl);
            m = __riscv_vmand_mm_b32(m, p3, vl);
            m = __riscv_vmand_mm_b32(m, p2, vl);
            any = __riscv_vmor_mm_b32(any, m, vl);

            m = __riscv_vmseq_vv_i64m2_b32(s12, sq0, vl);
            m = __riscv_vmand_mm_b32(m, p1, vl);
            m = __riscv_vmand_mm_b32(m, p2, vl);
            m = __riscv_vmand_mm_b32(m, p0, vl);
            any = __riscv_vmor_mm_b32(any, m, vl);

            m = __riscv_vmseq_vv_i64m2_b32(s12, sq3, vl);
            m = __riscv_vmand_mm_b32(m, p1, vl);
            m = __riscv_vmand_mm_b32(m, p2, vl);
            m = __riscv_vmand_mm_b32(m, p3, vl);
            any = __riscv_vmor_mm_b32(any, m, vl);

            m = __riscv_vmseq_vv_i64m2_b32(s13, sq0, vl);
            m = __riscv_vmand_mm_b32(m, p1, vl);
            m = __riscv_vmand_mm_b32(m, p3, vl);
            m = __riscv_vmand_mm_b32(m, p0, vl);
            any = __riscv_vmor_mm_b32(any, m, vl);

            m = __riscv_vmseq_vv_i64m2_b32(s13, sq2, vl);
            m = __riscv_vmand_mm_b32(m, p1, vl);
            m = __riscv_vmand_mm_b32(m, p3, vl);
            m = __riscv_vmand_mm_b32(m, p2, vl);
            any = __riscv_vmor_mm_b32(any, m, vl);

            m = __riscv_vmseq_vv_i64m2_b32(s23, sq0, vl);
            m = __riscv_vmand_mm_b32(m, p2, vl);
            m = __riscv_vmand_mm_b32(m, p3, vl);
            m = __riscv_vmand_mm_b32(m, p0, vl);
            any = __riscv_vmor_mm_b32(any, m, vl);

            m = __riscv_vmseq_vv_i64m2_b32(s23, sq1, vl);
            m = __riscv_vmand_mm_b32(m, p2, vl);
            m = __riscv_vmand_mm_b32(m, p3, vl);
            m = __riscv_vmand_mm_b32(m, p1, vl);
            any = __riscv_vmor_mm_b32(any, m, vl);

            if (__riscv_vfirst_m_b32(any, vl) >= 0) {
                return 1;
            }

            c += (int)vl;
        }
    }

    return 0;
}
