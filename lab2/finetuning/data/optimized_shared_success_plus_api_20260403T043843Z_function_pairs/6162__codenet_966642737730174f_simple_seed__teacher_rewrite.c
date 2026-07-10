/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6162
 * Dataset record id: teacher::codenet_966642737730174f_simple_seed::whitelist_strict_v1
 * sample_id: codenet_966642737730174f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int maxNum(const int *data, int length){
    int max_value = 0;
    for (int i = 0; i < length; ++i) {
        int v = data[i];
        max_value = (i == 0 || v > max_value) ? v : max_value;
    }
    return max_value;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int maxNum(const int *data, int length)
{
    if (length <= 0) return 0;

    const size_t len = (size_t)length;
    int max_value = data[0];
    if (len == 1) return max_value;

    size_t i = 1;
    size_t vl = __riscv_vsetvl_e32m8(len - i);
    vint32m8_t vmax = __riscv_vmv_v_x_i32m8((int32_t)max_value, vl);

    for (; i + vl <= len; i += vl) {
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(data + i), vl);
        vmax = __riscv_vmax_vv_i32m8(vmax, v, vl);
    }

    if (i < len) {
        size_t vlt = __riscv_vsetvl_e32m8(len - i);
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(data + i), vlt);
        vmax = __riscv_vmax_vv_i32m8(vmax, v, vlt);
        __riscv_vsetvl_e32m8(vl);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)max_value, 1);
    vint32m1_t vred = __riscv_vredmax_vs_i32m8_i32m1(vmax, vinit, vl);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
