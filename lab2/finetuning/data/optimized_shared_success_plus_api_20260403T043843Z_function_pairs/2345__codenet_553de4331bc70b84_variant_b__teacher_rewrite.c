/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2345
 * Dataset record id: teacher::codenet_553de4331bc70b84_variant_b::grounded_direct_v1
 * sample_id: codenet_553de4331bc70b84_variant_b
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
int count_target_2x2_blocks(const int *matrix, int rows, int cols, int target_sum)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;
    for (int i = 0; i < rows - 1; ++i) {
        int base0 = i * cols;
        int base1 = (i + 1) * cols;
        for (int j = 0; j < cols - 1; ++j) {
            int sum = matrix[base0 + j]
                    + matrix[base0 + j + 1]
                    + matrix[base1 + j]
                    + matrix[base1 + j + 1];
            if (sum == target_sum) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_2x2_blocks(const int *matrix, int rows, int cols, int target_sum)
{
    if (matrix == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int count = 0;
    const int col_limit = cols - 1;

    for (int i = 0; i < rows - 1; ++i) {
        const int base0 = i * cols;
        const int base1 = (i + 1) * cols;

        size_t vl_acc = __riscv_vsetvl_e32m4((size_t)col_limit);
        vuint32m4_t acc = __riscv_vmv_v_x_u32m4(0, vl_acc);

        int j = 0;
        while (j < col_limit) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(col_limit - j));

            const int32_t *p00 = (const int32_t *)(matrix + base0 + j);
            const int32_t *p01 = (const int32_t *)(matrix + base0 + j + 1);
            const int32_t *p10 = (const int32_t *)(matrix + base1 + j);
            const int32_t *p11 = (const int32_t *)(matrix + base1 + j + 1);

            vint32m4_t v00 = __riscv_vle32_v_i32m4(p00, vl);
            vint32m4_t v01 = __riscv_vle32_v_i32m4(p01, vl);
            vint32m4_t v10 = __riscv_vle32_v_i32m4(p10, vl);
            vint32m4_t v11 = __riscv_vle32_v_i32m4(p11, vl);

            vint32m4_t vsum = __riscv_vadd_vv_i32m4(v00, v01, vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, v10, vl);
            vsum = __riscv_vadd_vv_i32m4(vsum, v11, vl);

            vbool8_t m_eq = __riscv_vmseq_vx_i32m4_b8(vsum, target_sum, vl);
            vuint32m4_t inc = __riscv_vmv_v_x_u32m4(0, vl);
            inc = __riscv_vmerge_vxm_u32m4(inc, 1, m_eq, vl);
            acc = __riscv_vadd_vv_u32m4(acc, inc, vl);

            j += (int)vl;
        }

        vuint32m1_t row_sum = __riscv_vredsum_vs_u32m4_u32m1(acc, __riscv_vmv_v_x_u32m1(0, 1), vl_acc);
        count += (int)__riscv_vmv_x_s_u32m1_u32(row_sum);
    }

    return count;
}
