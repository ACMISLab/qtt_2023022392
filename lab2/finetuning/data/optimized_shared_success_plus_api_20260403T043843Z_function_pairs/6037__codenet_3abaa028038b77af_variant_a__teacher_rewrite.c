/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6037
 * Dataset record id: teacher::codenet_3abaa028038b77af_variant_a::whitelist_strict_v1
 * sample_id: codenet_3abaa028038b77af_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long strided_interval_score(const int *arr, int n, int l, int r, int step, int gate) {
    if (arr == 0 || n <= 0 || step <= 0) return 0;
    if (l < 0) l = 0;
    if (r > n) r = n;
    if (l >= r) return 0;

    const int *base = arr + l;
    int count = (r - l + step - 1) / step;

    int peak = base[0];
    int prev = base[0];
    long long score = 0;

    for (int k = 0; k < count; ++k) {
        int v = base[k * step];

        if (v > peak) peak = v;

        if (v >= gate) {
            score += (long long)(v - gate);
        } else if (v < prev) {
            score -= (long long)(prev - v);
        }

        prev = v;
    }

    return score + (long long)peak;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_interval_score(const int *arr, int n, int l, int r, int step, int gate)
{
    if (arr == 0 || n <= 0 || step <= 0) return 0;
    if (l < 0) l = 0;
    if (r > n) r = n;
    if (l >= r) return 0;

    const int *base = arr + l;
    int count = (r - l + step - 1) / step;

    int prev = base[0];
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vpeak = __riscv_vmv_v_x_i32m1(prev, vlmax);

    int k = 0;
    while (k < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *ptr = base + (ptrdiff_t)k * (ptrdiff_t)step;

        vint32m1_t vv = (step == 1)
                            ? __riscv_vle32_v_i32m1((const int32_t *)ptr, vl)
                            : __riscv_vlse32_v_i32m1((const int32_t *)ptr, byte_stride, vl);

        vpeak = __riscv_vmax_vv_i32m1(vpeak, vv, vl);

        vbool32_t m_gate = __riscv_vmsge_vx_i32m1_b32(vv, gate, vl);
        vint32m1_t diff_gate = __riscv_vsub_vx_i32m1(vv, gate, vl);
        vint64m2_t diff_gate64 = __riscv_vsext_vf2_i64m2(diff_gate, vl);
        vsum = __riscv_vadd_vv_i64m2_m(m_gate, vsum, diff_gate64, vl);

        const vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vv, prev, vl);
        vbool32_t m_lt_gate = __riscv_vmslt_vx_i32m1_b32(vv, gate, vl);
        vbool32_t m_lt_prev = __riscv_vmslt_vv_i32m1_b32(vv, vprev, vl);
        vbool32_t m_dec = __riscv_vmand_mm_b32(m_lt_gate, m_lt_prev, vl);

        vint32m1_t diff_dec = __riscv_vsub_vv_i32m1(vv, vprev, vl);
        vint64m2_t diff_dec64 = __riscv_vsext_vf2_i64m2(diff_dec, vl);
        vsum = __riscv_vadd_vv_i64m2_m(m_dec, vsum, diff_dec64, vl);

        prev = ptr[(ptrdiff_t)(vl - 1) * (ptrdiff_t)step];
        k += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t red_sum =
        __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
    long long score = __riscv_vmv_x_s_i64m1_i64(red_sum);

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t red_max = __riscv_vredmax_vs_i32m1_i32m1(vpeak, vpeak, vlmax);
    int peak = __riscv_vmv_x_s_i32m1_i32(red_max);

    return score + (long long)peak;
}
