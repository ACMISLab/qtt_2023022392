/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4492
 * Dataset record id: teacher::codenet_ad23918965a564cc_simple_seed::grounded_direct_v1
 * sample_id: codenet_ad23918965a564cc_simple_seed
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
int solve(const int *arr, int *out, int n, int x, int y) {
    int i = 0;
    int max = 0;
    while (i < n) {
        int r = (100 * arr[i] + 99) / (100 + x);
        int t = r * (100 + y) / 100;
        out[i] = t;
        if (t > max) max = t;
        ++i;
    }
    return max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *arr, int *out, int n, int x, int y)
{
    int maxv = 0;
    if (n <= 0) {
        return 0;
    }

    const int32_t denom1 = (int32_t)(100 + x);
    const int32_t mult2 = (int32_t)(100 + y);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; i += (int)vlmax) {
        size_t remaining = (size_t)(n - i);
        vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

        vint32m1_t va = __riscv_vle32_v_i32m1_m(mactive, arr + i, vlmax);
        va = __riscv_vmerge_vvm_i32m1(vzero32, va, mactive, vlmax);

        vint32m1_t vnum = __riscv_vmul_vx_i32m1(va, 100, vlmax);
        vnum = __riscv_vadd_vx_i32m1(vnum, 99, vlmax);

        vint32m1_t vr = __riscv_vdiv_vx_i32m1(vnum, denom1, vlmax);
        vint32m1_t vt = __riscv_vmul_vx_i32m1(vr, mult2, vlmax);
        vt = __riscv_vdiv_vx_i32m1(vt, 100, vlmax);
        vt = __riscv_vmerge_vvm_i32m1(vzero32, vt, mactive, vlmax);

        __riscv_vse32_v_i32m1_m(mactive, out + i, vt, vlmax);

        vmax = __riscv_vmax_vv_i32m1(vmax, vt, vlmax);
    }

    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vzero32, vlmax);
    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, vred, 1);
    maxv = (int)tmp[0];

    return maxv;
}
