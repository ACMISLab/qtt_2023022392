/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0350
 * Dataset record id: teacher::codenet_04909c67ccb3e0a5_variant_a::grounded_direct_v1
 * sample_id: codenet_04909c67ccb3e0a5_variant_a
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
int stride_combination_reduce(const int *arr, int len, int stride, int r, long long *out_sum)
{
    int i;
    if (!arr || !out_sum || len <= 0 || stride <= 0 || r < 0) {
        return -1;
    }

    long long total = 0;
    for (i = 0; i < len; i += stride) {
        int n = arr[i];
        int j;
        int k = r;
        long long comb = 1;

        if (n < 0) {
            n = -n;
        }

        if (k > n) {
            comb = 0;
        } else {
            if (k > n - k) {
                k = n - k;
            }
            for (j = 1; j <= k; ++j) {
                comb = (comb * (n - k + j)) / j;
            }
        }

        if (arr[i] & 1) {
            total += comb;
        } else if (comb > arr[i]) {
            total += comb - arr[i];
        } else {
            total += arr[i] - comb;
        }
    }

    *out_sum = total;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_combination_reduce(const int *arr, int len, int stride, int r, long long *out_sum)
{
    if (!arr || !out_sum || len <= 0 || stride <= 0 || r < 0) {
        return -1;
    }

    int steps = (len - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    long long total = 0;
    int processed = 0;
    long long r64 = (long long)r;

    while (processed < steps) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - processed));

        const int32_t *base = (const int32_t *)(const void *)(arr + (ptrdiff_t)processed * (ptrdiff_t)stride);
        vint32m1_t v_av = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint64m2_t v_av64 = __riscv_vwmul_vx_i64m2(v_av, 1, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(v_av64, 0, vl);
        vint64m2_t vneg = __riscv_vneg_v_i64m2(v_av64, vl);
        vint64m2_t n_abs = __riscv_vmerge_vvm_i64m2(v_av64, vneg, mneg, vl);

        vbool32_t m_invalid = __riscv_vmslt_vx_i64m2_b32(n_abs, r64, vl);
        vint64m2_t v_r = __riscv_vmv_v_x_i64m2(r64, vl);
        vint64m2_t n_adj = __riscv_vmerge_vvm_i64m2(n_abs, v_r, m_invalid, vl);
        vint64m2_t n_minus_r = __riscv_vsub_vv_i64m2(n_adj, v_r, vl);

        vbool32_t m_use_alt = __riscv_vmslt_vx_i64m2_b32(n_minus_r, r64, vl);
        vint64m2_t k = __riscv_vmerge_vvm_i64m2(v_r, n_minus_r, m_use_alt, vl);
        vint64m2_t base_nk = __riscv_vsub_vv_i64m2(n_adj, k, vl);

        vint64m2_t comb = __riscv_vmv_v_x_i64m2(1, vl);
        comb = __riscv_vmerge_vvm_i64m2(comb, __riscv_vmv_v_x_i64m2(0, vl), m_invalid, vl);

        for (int j = 1; j <= r; ++j) {
            vbool32_t m_act = __riscv_vmsgt_vx_i64m2_b32(k, (long long)(j - 1), vl);
            vint64m2_t term = __riscv_vadd_vx_i64m2(base_nk, (long long)j, vl);
            vint64m2_t prod = __riscv_vmul_vv_i64m2(comb, term, vl);
            vint64m2_t vj = __riscv_vmv_v_x_i64m2((long long)j, vl);
            vint64m2_t upd = __riscv_vdiv_vv_i64m2(prod, vj, vl);
            comb = __riscv_vmerge_vvm_i64m2(comb, upd, m_act, vl);
        }

        vint64m2_t diff = __riscv_vsub_vv_i64m2(comb, v_av64, vl);
        vbool32_t m_diff_neg = __riscv_vmslt_vx_i64m2_b32(diff, 0, vl);
        vint64m2_t diff_neg = __riscv_vneg_v_i64m2(diff, vl);
        vint64m2_t absdiff = __riscv_vmerge_vvm_i64m2(diff, diff_neg, m_diff_neg, vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(v_av, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);
        vint64m2_t addend = __riscv_vmerge_vvm_i64m2(absdiff, comb, m_odd, vl);

        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(addend, vzero1, vl);
        total += (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

        processed += (int)vl;
    }

    *out_sum = total;
    return 0;
}
