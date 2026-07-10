/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2271
 * Dataset record id: teacher::codenet_52228849dfbef241_simple_seed::grounded_direct_v1
 * sample_id: codenet_52228849dfbef241_simple_seed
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
int simple_seed_min(const int *arr, int n) {
    int e = 1000000;
    for (int i = 0; i < n; ++i) {
        int v = arr[i] + i;
        e = v < e ? v : e;
    }
    return e;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_min(const int *arr, int n)
{
    int e = 1000000;
    if (n <= 0) {
        return e;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1((int32_t)e, vlmax);

    for (int i = 0; i < n; i += (int)vlmax) {
        int remaining = n - i;
        vbool32_t mact = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        vint32m1_t va =
            __riscv_vle32_v_i32m1_m(mact, (const int32_t *)(arr + i), vlmax);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vlmax);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
        vint32m1_t vv = __riscv_vadd_vv_i32m1(va, vidx, vlmax);
        vbool32_t minact = __riscv_vmnot_m_b32(mact, vlmax);
        vv = __riscv_vmerge_vxm_i32m1(vv, (int32_t)e, minact, vlmax);

        vmin = __riscv_vmin_vv_i32m1(vmin, vv, vlmax);
    }

    vint32m1_t red =
        __riscv_vredmin_vs_i32m1_i32m1(vmin, __riscv_vmv_v_x_i32m1((int32_t)e, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}
