/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7166
 * Dataset record id: teacher::codenet_ffa003e51f419236_simple_seed::grounded_direct_v1
 * sample_id: codenet_ffa003e51f419236_simple_seed
 * split: val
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
int compute_days_simple(const int *arr, int y, int m) {
    int days = 0;
    int limit = y > m ? y : m;
    int y_mod3 = y % 3;
    for (int i = 1; i < limit; ++i) {
        int load = arr[i];
        int add_y = (i < y) * ((i % 3 == 0) ? 200 : 195);
        int add_m = (i < m) * (((i % 2 == 0) && (y_mod3 != 0)) ? 19 : 0);
        days += load + add_y + add_m;
    }
    return days;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_days_simple(const int *arr, int y, int m)
{
    int limit = (y > m) ? y : m;
    if (limit <= 1) {
        return 0;
    }

    int y_mod3 = y % 3;

    const int32_t *base = (const int32_t *)arr;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(limit - 1));
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < limit;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(base + i, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        i += (int)vl;
    }

    vint32m1_t vres =
        __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int days = __riscv_vmv_x_s_i32m1_i32(vres);

    if (y > 1) {
        int n = y - 1;
        int div3 = n / 3;
        days += n * 195 + div3 * 5;
    }

    if ((y_mod3 != 0) && (m > 1)) {
        int count_even = (m - 1) / 2;
        days += 19 * count_even;
    }

    return days;
}
