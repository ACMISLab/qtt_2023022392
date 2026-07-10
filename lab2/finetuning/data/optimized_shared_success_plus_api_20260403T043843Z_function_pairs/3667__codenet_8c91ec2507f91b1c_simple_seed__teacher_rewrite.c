/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3667
 * Dataset record id: teacher::codenet_8c91ec2507f91b1c_simple_seed::grounded_direct_v1
 * sample_id: codenet_8c91ec2507f91b1c_simple_seed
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
int compute_ansmax_ansmin_gap(const int *t, int ll) {
    int ansmax = 0;
    int ansmin = 0;
    int k = 1;
    for (int i = 0; i < ll; ++i) {
        ansmax += k * t[i];
        ansmin += k * t[ll - 1 - i];
        k *= 10;
    }
    return ansmax - ansmin;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_ansmax_ansmin_gap(const int *t, int ll)
{
    if (ll <= 0) {
        return 0;
    }

    const size_t n = (size_t)ll;
    const size_t vlmax = __riscv_vsetvl_e32m1(n);
    if (vlmax == 0) {
        return 0;
    }

    const size_t vec_n = (n / vlmax) * vlmax;
    const int32_t *pt = (const int32_t *)t;

    int32_t wbuf[vlmax];
    int k = 1;
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    const ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int32_t);

    for (size_t i = 0; i < vec_n; i += vlmax) {
        for (size_t j = 0; j < vlmax; ++j) {
            wbuf[j] = k;
            k *= 10;
        }

        const size_t vl = vlmax;
        const vint32m1_t vw = __riscv_vle32_v_i32m1(wbuf, vl);
        const vint32m1_t va = __riscv_vle32_v_i32m1(pt + i, vl);
        const int32_t *pr = pt + (ptrdiff_t)(ll - 1) - (ptrdiff_t)i;
        const vint32m1_t vb = __riscv_vlse32_v_i32m1(pr, neg_stride, vl);

        const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);
        const vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vdiff, vw, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
    }

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    int64_t partial[1];
    __riscv_vse64_v_i64m1(partial, vred, 1);

    long long sum = (long long)partial[0];
    for (size_t i = vec_n; i < n; ++i) {
        int diff = t[i] - t[n - 1 - i];
        sum += (long long)k * (long long)diff;
        k *= 10;
    }

    return (int)sum;
}
