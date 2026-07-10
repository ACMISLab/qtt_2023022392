/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7124
 * Dataset record id: teacher::codenet_da46183ad7815797_simple_seed::grounded_direct_v1
 * sample_id: codenet_da46183ad7815797_simple_seed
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
int compute_day(const int *arr, int n, int a) {
    int day = 0;
    for (int i = 0; i < n; ++i) {
        int v = arr[i];
        day += (v % 3 == 0) ? 200 : 195;
        day += (a % 3 != 0 && i % 2 == 0) ? 19 : 20;
        day += 1;
    }
    return day;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_day(const int *arr, int n, int a)
{
    if (n <= 0) return 0;

    int day = 216 * n;
    if ((a % 3) != 0) {
        day -= (n + 1) / 2;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);

        vint32m1_t rem = __riscv_vrem_vx_i32m1(v, 3, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);

        vacc = __riscv_vadd_vx_i32m1_m(m, vacc, 1, vl);
        i += (int)vl;
    }

    size_t vlred = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlred);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlred);
    int count_div3 = __riscv_vmv_x_s_i32m1_i32(vred);

    day += 5 * count_div3;
    return day;
}
