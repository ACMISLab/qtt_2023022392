/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4865
 * Dataset record id: teacher::codenet_be7a6c2df2152550_simple_seed::grounded_direct_v1
 * sample_id: codenet_be7a6c2df2152550_simple_seed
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
int multiply_array_elements(const int *arr, int n) {
    int x = 1;
    for (int i = 0; i < n; ++i)
        x *= arr[i];
    return x;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int multiply_array_elements(const int *arr, int n)
{
    if (n <= 0) {
        return 1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vprod = __riscv_vmv_v_x_i32m1(1, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + i), vl);
        vprod = __riscv_vmul_vv_i32m1(vprod, v, vl);
        i += (int)vl;
    }

    size_t len = vlmax;
    while (len > 1) {
        size_t half = len >> 1;
        size_t newlen = half + (len & 1);

        size_t vl = __riscv_vsetvl_e32m1(len);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t idx_even = __riscv_vadd_vv_u32m1(vid, vid, vl);
        vuint32m1_t idx_odd = __riscv_vadd_vx_u32m1(idx_even, 1, vl);

        vint32m1_t ve = __riscv_vrgather_vv_i32m1(vprod, idx_even, vl);
        vint32m1_t vo = __riscv_vrgather_vv_i32m1(vprod, idx_odd, vl);

        vbool32_t m_pair = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)half, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vo = __riscv_vmerge_vvm_i32m1(vone, vo, m_pair, vl);

        size_t vl_new = __riscv_vsetvl_e32m1(newlen);
        vprod = __riscv_vmul_vv_i32m1(ve, vo, vl_new);
        len = newlen;
    }

    int out[1];
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(out, vprod, vl1);
    return out[0];
}
