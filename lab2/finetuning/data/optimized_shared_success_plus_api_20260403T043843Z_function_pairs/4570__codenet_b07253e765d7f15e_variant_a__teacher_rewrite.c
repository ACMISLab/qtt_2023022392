/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4570
 * Dataset record id: teacher::codenet_b07253e765d7f15e_variant_a::grounded_direct_v1
 * sample_id: codenet_b07253e765d7f15e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
long long strided_weighted_reduction(const int *arr, int n, int step, int threshold) {
    if (arr == 0 || n <= 0 || step <= 0) {
        return 0;
    }

    long long sum = 0;
    for (int i = step; i < n; i += step) {
        int v = arr[i];
        long long term = (long long)(i + step) * v * v;

        if (v >= threshold) {
            sum += term;
        } else {
            sum += term / (step + 1);
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_weighted_reduction(const int *arr, int n, int step, int threshold)
{
    if (arr == 0 || n <= 0 || step <= 0) {
        return 0;
    }

    const int total = (n - 1) / step;
    if (total <= 0) {
        return 0;
    }

    const ptrdiff_t bstride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    const int64_t denom = (int64_t)step + 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int k = 0;
    while (k < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - k));

        const int *base = arr + (k + 1) * step;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, bstride, vl);
        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, threshold, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vfactor = __riscv_vadd_vx_u32m1(vid, (uint32_t)(k + 2), vl);
        vuint32m1_t w_u32 = __riscv_vmul_vx_u32m1(vfactor, (uint32_t)step, vl);
        vint32m1_t w_i32 = __riscv_vreinterpret_v_u32m1_i32m1(w_u32);

        vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
        vint64m2_t w64 = __riscv_vwadd_vx_i64m2(w_i32, 0, vl);

        vint64m2_t vsq = __riscv_vmul_vv_i64m2(v64, v64, vl);
        vint64m2_t vterm = __riscv_vmul_vv_i64m2(vsq, w64, vl);
        vint64m2_t vdiv = __riscv_vdiv_vx_i64m2(vterm, denom, vl);

        vint64m2_t vsel = __riscv_vmerge_vvm_i64m2(vdiv, vterm, m_ge, vl);
        vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, vsel, vl);

        k += (int)vl;
    }

    (void)__riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
}
