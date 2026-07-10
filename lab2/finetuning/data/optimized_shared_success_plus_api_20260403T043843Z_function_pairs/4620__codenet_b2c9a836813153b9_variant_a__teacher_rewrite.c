/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4620
 * Dataset record id: teacher::codenet_b2c9a836813153b9_variant_a::grounded_direct_v1
 * sample_id: codenet_b2c9a836813153b9_variant_a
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
int stepwise_tolerance_reduce(const int *a, const int *b, int n, int step, int tolerance) {
    int score = 0;
    if (n <= 0 || step <= 0) return 0;
    if (tolerance < 0) tolerance = 0;

    for (int i = 0; i < n; i += step) {
        long long diff = (long long)a[i] - (long long)b[i];
        if (diff < 0) diff = -diff;

        if (diff <= tolerance) {
            score += (int)(tolerance - diff + 1);
        } else {
            score -= 1;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stepwise_tolerance_reduce(const int *a, const int *b, int n, int step, int tolerance)
{
    if (n <= 0 || step <= 0) return 0;
    if (tolerance < 0) tolerance = 0;

    const int count = (n - 1) / step + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    const long long tol64 = (long long)tolerance;
    const long long tol1 = (long long)tolerance + 1LL;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int j = 0; j < count; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));

        const int *ap = a + (ptrdiff_t)j * (ptrdiff_t)step;
        const int *bp = b + (ptrdiff_t)j * (ptrdiff_t)step;

        const vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)ap, byte_stride, vl);
        const vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)bp, byte_stride, vl);

        const vint64m2_t va64 = __riscv_vwadd_vx_i64m2(va, 0, vl);
        const vint64m2_t vb64 = __riscv_vwadd_vx_i64m2(vb, 0, vl);
        vint64m2_t diff = __riscv_vsub_vv_i64m2(va64, vb64, vl);

        const vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(diff, 0, vl);
        const vint64m2_t vneg = __riscv_vneg_v_i64m2(diff, vl);
        diff = __riscv_vmerge_vvm_i64m2(diff, vneg, mneg, vl);

        const vbool32_t minrange = __riscv_vmsle_vx_i64m2_b32(diff, tol64, vl);
        const vint64m2_t vtol1 = __riscv_vmv_v_x_i64m2(tol1, vl);
        const vint64m2_t vpos = __riscv_vsub_vv_i64m2(vtol1, diff, vl);
        const vint64m2_t vminus1 = __riscv_vmv_v_x_i64m2(-1LL, vl);
        const vint64m2_t contrib = __riscv_vmerge_vvm_i64m2(vminus1, vpos, minrange, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, contrib, vl);
        j += (int)vl;
    }

    const vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
    int64_t tmp[1];
    const size_t vl1 = __riscv_vsetvl_e64m1(1);
    __riscv_vse64_v_i64m1(tmp, vred, vl1);
    return (int)tmp[0];
}
