/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1864
 * Dataset record id: teacher::codenet_42acd634de6ee308_simple_seed::grounded_direct_v1
 * sample_id: codenet_42acd634de6ee308_simple_seed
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
int mark_divisible(const int *arr, int *flags, int n, int divisor){
    int count = 0;
    int d = divisor == 0 ? 1 : divisor;
    for (int i = 0; i < n; ++i){
        int v = arr[i];
        int p = (v % d == 0);
        flags[i] = p;
        count += p;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_divisible(const int *arr, int *flags, int n, int divisor)
{
    int count = 0;
    int d = (divisor == 0) ? 1 : divisor;

    if (n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vrem = __riscv_vrem_vx_i32m1(va, d, vl);

        vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vf = __riscv_vmerge_vxm_i32m1(vzero, 1, m_div, vl);
        __riscv_vse32_v_i32m1((int32_t *)(flags + i), vf, vl);

        count += (int)__riscv_vcpop_m_b32(m_div, vl);
        i += (int)vl;
    }

    return count;
}
