/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6323
 * Dataset record id: teacher::codenet_38a6ceb42e6272a0_simple_seed::skeleton_first_v1
 * sample_id: codenet_38a6ceb42e6272a0_simple_seed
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
int sieve(int a, const int *is_prime) {
    int p = 0;
    for (int i = a + 1; i <= a * 2; ++i) {
        p += (is_prime[i] != 0);
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve(int a, const int *is_prime) {
    if (a <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)is_prime;
    const int start = a + 1;
    const int n = a;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(base + (start + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, inc, vl);

        i += (int)vl;
    }

    vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(sumv);
}
