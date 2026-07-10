/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3316
 * Dataset record id: teacher::codenet_7df3ca1e62c72a20_simple_seed::grounded_direct_v1
 * sample_id: codenet_7df3ca1e62c72a20_simple_seed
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
int count_digit_occurrences(const int *digits, int n, int target) {
    int ans = 0;
    for (int i = 0; i < n; ++i) {
        ans += (digits[i] == target);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_occurrences(const int *digits, int n, int target)
{
    if (n <= 0) return 0;

    int i = 0;
    const int32_t t = (int32_t)target;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(digits + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, t, vl);
        vacc = __riscv_vadd_vx_i32m1_m(m, vacc, 1, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
