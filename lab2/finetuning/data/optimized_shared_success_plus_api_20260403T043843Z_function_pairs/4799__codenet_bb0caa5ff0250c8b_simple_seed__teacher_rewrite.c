/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4799
 * Dataset record id: teacher::codenet_bb0caa5ff0250c8b_simple_seed::grounded_direct_v1
 * sample_id: codenet_bb0caa5ff0250c8b_simple_seed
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
int count_primes_upper_half(const int *arr, int N) {
    int res = 0;
    for (int i = (N / 2) + 1; i <= N; ++i) {
        res += arr[i] != 0;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_primes_upper_half(const int *arr, int N)
{
    int start = (N / 2) + 1;
    if (start > N) {
        return 0;
    }

    int remaining = N - start + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < remaining; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + start + i), vl);

        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, m_nz, vl);
        acc = __riscv_vadd_vv_i32m1(acc, vone, vl);

        i += (int)vl;
    }

    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(acc, vacc0, vlmax);

    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, vsum, vl1);
    return (int)tmp[0];
}
