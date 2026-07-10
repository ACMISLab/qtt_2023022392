/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5642
 * Dataset record id: teacher::codenet_e473d7c1ababcf04_simple_seed::grounded_direct_v1
 * sample_id: codenet_e473d7c1ababcf04_simple_seed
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
int update_min_column_cost(const int *toast, int r, int c, int min) {
    int sum = 0;
    for (int i = 0; i < c; ++i) {
        int ones = 0;
        for (int j = 0; j < r; ++j) {
            ones += (*(toast + j * c + i) != 0);
        }
        int zeros = r - ones;
        sum += (ones < zeros) ? ones : zeros;
    }
    return (sum < min) ? sum : min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_min_column_cost(const int *toast, int r, int c, int min)
{
    int sum = 0;

    if (c > 0) {
        int col = 0;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (col < c) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - col));
            vint32m1_t vones = __riscv_vmv_v_x_i32m1(0, vl);

            for (int j = 0; j < r; ++j) {
                const int32_t *rowp = (const int32_t *)(toast + (int64_t)j * (int64_t)c + col);
                vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
                vones = __riscv_vadd_vx_i32m1_m(m, vones, 1, vl);
            }

            vint32m1_t vr = __riscv_vmv_v_x_i32m1((int32_t)r, vl);
            vint32m1_t vzeros = __riscv_vsub_vv_i32m1(vr, vones, vl);
            vint32m1_t vcost = __riscv_vmin_vv_i32m1(vones, vzeros, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vcost, vl);

            col += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        sum = (int)__riscv_vmv_x_s_i32m1_i32(vtot);
    }

    return (sum < min) ? sum : min;
}
