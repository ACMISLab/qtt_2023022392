/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7062
 * Dataset record id: teacher::codenet_bf149538f2751689_simple_seed::grounded_direct_v1
 * sample_id: codenet_bf149538f2751689_simple_seed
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
void mark_not_divisible(const int *arr, int *out, int n, int d) {
    for (int i = 0; i < n; ++i) {
        int x = arr[i];
        int valid = (x > 1) && (d > 1) && (x % d != 0);
        out[i] = valid;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stdint.h>

void mark_not_divisible(const int *arr, int *out, int n, int d)
{
    if (n <= 0) {
        return;
    }

    const int32_t *in = (const int32_t *)arr;
    int32_t *dst = (int32_t *)out;

    if (d <= 1) {
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst + i, vzero, vl);
            i += (int)vl;
        }
        return;
    }

    const int32_t div = (int32_t)d;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vle32_v_i32m1(in + i, vl);
        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, div, vl);

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(1, vl);

        vbool32_t m_x_le_1 = __riscv_vmsle_vx_i32m1_b32(vx, 1, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, 0, m_x_le_1, vl);

        vbool32_t m_rem_eq_0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, 0, m_rem_eq_0, vl);

        __riscv_vse32_v_i32m1(dst + i, vout, vl);
        i += (int)vl;
    }
}
