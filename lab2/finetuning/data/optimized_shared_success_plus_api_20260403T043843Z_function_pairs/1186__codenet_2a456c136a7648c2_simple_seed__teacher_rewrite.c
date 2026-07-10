/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1186
 * Dataset record id: teacher::codenet_2a456c136a7648c2_simple_seed::grounded_direct_v1
 * sample_id: codenet_2a456c136a7648c2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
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
int max_min_value_diff(const int *restrict t, int l) {
    int max_v = 0;
    for (int i = l - 1; i >= 0; --i) {
        max_v = max_v * 10 + t[i];
    }
    int min_v = 0;
    for (int i = 0; i < l; ++i) {
        min_v = min_v * 10 + t[i];
    }
    return max_v - min_v;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_min_value_diff(const int *restrict t, int l)
{
    if (l <= 0) {
        return 0;
    }

    int32_t pow10[l];
    pow10[0] = 1;
    for (int i = 1; i < l; ++i) {
        pow10[i] = pow10[i - 1] * 10;
    }

    int32_t rev[l];
    for (int i = 0; i < l; ++i) {
        rev[i] = (int32_t)t[l - 1 - i];
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)l);
    vint32m1_t acc_max = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t acc_min = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    int vec_limit = l - (l % (int)vl);
    for (; i < vec_limit; i += (int)vl) {
        vint32m1_t v_t = __riscv_vle32_v_i32m1((const int32_t *)(t + i), vl);
        vint32m1_t v_r = __riscv_vle32_v_i32m1((const int32_t *)(rev + i), vl);
        vint32m1_t v_p = __riscv_vle32_v_i32m1((const int32_t *)(pow10 + i), vl);

        acc_max = __riscv_vadd_vv_i32m1(acc_max, __riscv_vmul_vv_i32m1(v_t, v_p, vl), vl);
        acc_min = __riscv_vadd_vv_i32m1(acc_min, __riscv_vmul_vv_i32m1(v_r, v_p, vl), vl);
    }

    vint32m1_t sum_max_vec = __riscv_vredsum_vs_i32m1_i32m1(acc_max, vzero, vl);
    vint32m1_t sum_min_vec = __riscv_vredsum_vs_i32m1_i32m1(acc_min, vzero, vl);
    int32_t max_v = __riscv_vmv_x_s_i32m1_i32(sum_max_vec);
    int32_t min_v = __riscv_vmv_x_s_i32m1_i32(sum_min_vec);

    for (; i < l; ++i) {
        max_v += (int32_t)t[i] * pow10[i];
        min_v += rev[i] * pow10[i];
    }

    return (int)(max_v - min_v);
}
