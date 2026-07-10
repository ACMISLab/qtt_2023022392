/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2845
 * Dataset record id: teacher::codenet_6894b5622d4d64d3_simple_seed::grounded_direct_v1
 * sample_id: codenet_6894b5622d4d64d3_simple_seed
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
int check(const int *prime, int min) {
    int ans = 0;
    for (int i = min + 1; i < min * 2 + 1; ++i) {
        ans += (prime[i] != 0);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(const int *prime, int min)
{
    if (min <= 0) return 0;

    const int n = min;
    const __INT32_TYPE__ *p = (const __INT32_TYPE__ *)(prime + (min + 1));

    __SIZE_TYPE__ vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n;) {
        __SIZE_TYPE__ vl = __riscv_vsetvl_e32m1((__SIZE_TYPE__)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vacc = __riscv_vadd_vx_i32m1_m(m, vacc, 1, vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
