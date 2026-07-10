/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4742
 * Dataset record id: teacher::codenet_b86f64bb88e700ea_simple_seed::grounded_direct_v1
 * sample_id: codenet_b86f64bb88e700ea_simple_seed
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
int sum_used(int h, int w, const int *used) {
    int ans = 0;
    for (int i = 0; i < h * w; ++i) {
        ans += used[i];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_used(int h, int w, const int *used)
{
    int total = h * w;
    if (total <= 0) {
        return 0;
    }

    const int32_t *p = (const int32_t *)used;
    size_t n = (size_t)total;
    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
        i += vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t out = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&out, red, vl1);

    return (int)out;
}
