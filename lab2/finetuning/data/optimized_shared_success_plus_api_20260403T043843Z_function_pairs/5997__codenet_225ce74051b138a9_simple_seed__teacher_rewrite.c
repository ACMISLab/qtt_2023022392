/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5997
 * Dataset record id: teacher::codenet_225ce74051b138a9_simple_seed::whitelist_strict_v1
 * sample_id: codenet_225ce74051b138a9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int count_column_majority(const int *vvi, int rows, int cols) {
    int cnt = 0;
    for (int i = 0; i < cols; ++i) {
        int b = 0;
        for (int j = 0; j < rows; ++j) {
            if (vvi[j * cols + i] == 1) {
                ++b;
            }
        }
        cnt += (b > rows - b) ? b : (rows - b);
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_column_majority(const int *vvi, int rows, int cols)
{
    int cnt = 0;

    for (int i = 0; i < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - i));

        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < rows; ++j) {
            const int32_t *rowp = (const int32_t *)(vvi + (size_t)j * (size_t)cols + (size_t)i);
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t m_is1 = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            acc = __riscv_vadd_vx_i32m1_m(m_is1, acc, 1, vl);
        }

        vint32m1_t vrows = __riscv_vmv_v_x_i32m1(rows, vl);
        vint32m1_t nb = __riscv_vsub_vv_i32m1(vrows, acc, vl);
        vint32m1_t maj = __riscv_vmax_vv_i32m1(acc, nb, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(maj, vzero, vl);
        cnt += (int)__riscv_vmv_x_s_i32m1_i32(vsum);

        i += (int)vl;
    }

    return cnt;
}
