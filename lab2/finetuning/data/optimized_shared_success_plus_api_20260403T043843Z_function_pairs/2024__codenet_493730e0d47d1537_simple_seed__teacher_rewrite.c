/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2024
 * Dataset record id: teacher::codenet_493730e0d47d1537_simple_seed::grounded_direct_v1
 * sample_id: codenet_493730e0d47d1537_simple_seed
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
int sum_and_zero_row_range(int *restrict m, int width, int h, int l, int r) {
    int sum = 0;
    int base = h * width;
    for (int i = l; i < r; ++i) {
        int idx = base + i;
        sum += m[idx];
        m[idx] = 0;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_and_zero_row_range(int *restrict m, int width, int h, int l, int r)
{
    if (l >= r) {
        return 0;
    }

    int base = h * width;
    int *p = m + base + l;
    size_t n = (size_t)(r - l);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);

        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(p + i, vz, vl);

        i += vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
