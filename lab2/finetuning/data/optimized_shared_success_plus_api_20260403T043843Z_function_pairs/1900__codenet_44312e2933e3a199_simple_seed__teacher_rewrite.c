/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1900
 * Dataset record id: teacher::codenet_44312e2933e3a199_simple_seed::grounded_direct_v1
 * sample_id: codenet_44312e2933e3a199_simple_seed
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
int solve(const int *arr, int n, int e) {
    int min_mum = e;
    for (int i = 0; i < n; ++i) {
        int x = e - arr[i];
        if (x >= 0 && x < min_mum) {
            min_mum = x;
        }
    }
    return min_mum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *arr, int n, int e)
{
    if (n <= 0) {
        return e;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1((int32_t)e, vlmax);

    for (int i = 0; i < n; i += (int)vlmax) {
        unsigned int rem = (unsigned int)(n - i);
        vbool32_t in_range = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);
        vint32m1_t va = __riscv_vle32_v_i32m1_m(in_range, (const int32_t *)(arr + i), vlmax);

        vint32m1_t vneg = __riscv_vmul_vx_i32m1(va, -1, vlmax);
        vint32m1_t vx = __riscv_vadd_vx_i32m1(vneg, (int32_t)e, vlmax);

        vbool32_t x_ge0 = __riscv_vmsge_vx_i32m1_b32(vx, 0, vlmax);
        vbool32_t valid = __riscv_vmand_mm_b32(in_range, x_ge0, vlmax);
        vbool32_t invalid = __riscv_vmnot_m_b32(valid, vlmax);

        vint32m1_t vx_sel = __riscv_vmerge_vxm_i32m1(vx, (int32_t)e, invalid, vlmax);
        vbest = __riscv_vmin_vv_i32m1(vbest, vx_sel, vlmax);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)e, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
