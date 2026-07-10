/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3658
 * Dataset record id: teacher::codenet_8c1cfae647712a70_variant_b::grounded_direct_v1
 * sample_id: codenet_8c1cfae647712a70_variant_b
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
int count_balanced_3x3_blocks(const int *mat, int rows, int cols, int target)
{
    int hits = 0;
    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            int sum = 0;
            for (int k = -1; k <= 1; ++k) {
                const int *row_ptr = mat + (i + k) * cols + (j - 1);
                for (int l = 0; l < 3; ++l) {
                    sum += row_ptr[l];
                }
            }

            int diag = mat[(i - 1) * cols + (j - 1)] + mat[(i + 1) * cols + (j + 1)];
            int anti = mat[(i - 1) * cols + (j + 1)] + mat[(i + 1) * cols + (j - 1)];

            if (sum + diag - anti == target) {
                ++hits;
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_balanced_3x3_blocks(const int *mat, int rows, int cols, int target)
{
    int hits = 0;
    if (rows < 3 || cols < 3) {
        return 0;
    }

    const int inner_cols = cols - 2;

    for (int i = 1; i < rows - 1; ++i) {
        int c = 0;
        while (c < inner_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - c));

            const int32_t *top = (const int32_t *)(mat + (i - 1) * cols + c);
            const int32_t *mid = (const int32_t *)(mat + i * cols + c);
            const int32_t *bot = (const int32_t *)(mat + (i + 1) * cols + c);

            vint32m1_t t0 = __riscv_vle32_v_i32m1(top, vl);
            vint32m1_t t1 = __riscv_vle32_v_i32m1(top + 1, vl);
            vint32m1_t t2 = __riscv_vle32_v_i32m1(top + 2, vl);

            vint32m1_t m0 = __riscv_vle32_v_i32m1(mid, vl);
            vint32m1_t m1 = __riscv_vle32_v_i32m1(mid + 1, vl);
            vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + 2, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(bot, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(bot + 1, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + 2, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(t0, t1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, t2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, m2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);

            vint32m1_t diag = __riscv_vadd_vv_i32m1(t0, b2, vl);
            vint32m1_t anti = __riscv_vadd_vv_i32m1(t2, b0, vl);

            vint32m1_t expr = __riscv_vadd_vv_i32m1(sum, diag, vl);
            expr = __riscv_vsub_vv_i32m1(expr, anti, vl);
            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(expr, target, vl);
            hits += (int)__riscv_vcpop_m_b32(m_eq, vl);

            c += (int)vl;
        }
    }

    return hits;
}
