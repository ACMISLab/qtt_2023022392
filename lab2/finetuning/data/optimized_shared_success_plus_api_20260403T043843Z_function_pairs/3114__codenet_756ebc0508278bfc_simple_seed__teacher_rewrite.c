/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3114
 * Dataset record id: teacher::codenet_756ebc0508278bfc_simple_seed::grounded_direct_v1
 * sample_id: codenet_756ebc0508278bfc_simple_seed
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
void mark_non_factors(const int *arr, int *out, int n, int x) {
    for (int i = 0; i < n; ++i) {
        int v = arr[i];
        out[i] = (x > 1) && (v % x != 0);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_non_factors(const int *arr, int *out, int n, int x)
{
    if (n <= 0) return;

    if (x <= 1) {
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + i), vzero, vl);
            i += (int)vl;
        }
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vint32m1_t vrem = __riscv_vrem_vx_i32m1(va, x, vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero, vone, nz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);
        i += (int)vl;
    }
}
