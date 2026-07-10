/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4965
 * Dataset record id: teacher::codenet_c26ca605b0179790_simple_seed::grounded_direct_v1
 * sample_id: codenet_c26ca605b0179790_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int column_balance_score(const int *a, int r, int c) {
    int sum = 0;
    for (int i = 0; i < c; ++i) {
        int ones = 0;
        for (int idx = i; idx < r * c; idx += c) {
            ones += (*(a + idx) != 0);
        }
        int zeros = r - ones;
        sum += ones > zeros ? ones : zeros;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_balance_score(const int *a, int r, int c)
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    size_t remaining_cols = (size_t)c;
    size_t vl = __riscv_vsetvl_e32m1(remaining_cols);
    size_t vlmax = vl;

    vint32m1_t sum_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int j = 0;
    while (remaining_cols > 0) {
        vl = __riscv_vsetvl_e32m1(remaining_cols);

        vint32m1_t ones = __riscv_vmv_v_x_i32m1(0, vl);
        for (int row = 0; row < r; ++row) {
            const int *rowp = a + row * c + j;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)rowp, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            ones = __riscv_vadd_vx_i32m1_m(m_nz, ones, 1, vl);
        }

        vint32m1_t zeros = __riscv_vrsub_vx_i32m1(ones, r, vl);
        vbool32_t m_ge = __riscv_vmsge_vv_i32m1_b32(ones, zeros, vl);
        vint32m1_t mx = __riscv_vmerge_vvm_i32m1(zeros, ones, m_ge, vl);

        sum_acc = __riscv_vadd_vv_i32m1(sum_acc, mx, vl);

        j += (int)vl;
        remaining_cols -= vl;
    }

    vint32m1_t red =
        __riscv_vredsum_vs_i32m1_i32m1(sum_acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
