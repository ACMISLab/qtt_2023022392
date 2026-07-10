/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4845
 * Dataset record id: teacher::codenet_bdc21fac3ed417a3_simple_seed::grounded_direct_v1
 * sample_id: codenet_bdc21fac3ed417a3_simple_seed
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
void mark_divisible(const int *arr, int *out, int n, int divisor) {
    for (int i = 0; i < n; ++i) {
        int v = arr[i];
        out[i] = (divisor != 0) && (v % divisor == 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_divisible(const int *arr, int *out, int n, int divisor)
{
    int i = 0;
    const int32_t d = (int32_t)divisor;

    if (d == 0) {
        for (; i < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            __riscv_vse32_v_i32m1((int32_t *)(out + i), __riscv_vmv_v_x_i32m1(0, vl),
                                  vl);
            i += (int)vl;
        }
        return;
    }

    for (; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vr = __riscv_vrem_vx_i32m1(va, d, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vr, 0, vl);

        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vo = __riscv_vmerge_vxm_i32m1(vz, 1, m, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vo, vl);
        i += (int)vl;
    }
}
