/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4688
 * Dataset record id: teacher::codenet_b5cce67869845618_variant_a::grounded_direct_v1
 * sample_id: codenet_b5cce67869845618_variant_a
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
int stride_conditional_reduction(const int *data, int n, int r, int stride, int threshold, long long *result) {
    if (data == 0 || result == 0 || n <= 0 || r < 0 || r > n) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    long long coeff = 1;
    long long sum = 0;
    int steps = n - r;

    for (int i = 0; i < steps; ++i) {
        coeff = (coeff * (long long)(n - i)) / (long long)(i + 1);

        int idx = (i * stride) % n;
        int v = *(data + idx);

        if (v > threshold) {
            sum += ((v & 1) == 0) ? (long long)v * coeff : (long long)v;
        } else {
            sum -= (long long)(threshold - v);
        }
    }

    *result = sum;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_reduction(const int *data, int n, int r, int stride, int threshold, long long *result)
{
    if (data == 0 || result == 0 || n <= 0 || r < 0 || r > n) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int steps = n - r;
    if (steps <= 0) {
        *result = 0;
        return 0;
    }

    long long coeff = 1;
    int i = 0;
    int idx = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vth = __riscv_vmv_v_x_i32m1(threshold, vl);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

    while (i < steps) {
        int remaining = steps - i;
        int linear = 1 + (n - 1 - idx) / stride;
        int chunk_req = remaining < linear ? remaining : linear;
        int chunk = chunk_req < (int)vl ? chunk_req : (int)vl;
        if (chunk <= 0) {
            break;
        }

        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)chunk, vl);
        vint32m1_t vvals_raw = __riscv_vlse32_v_i32m1_m(m, data + idx, byte_stride, vl);
        vint32m1_t vvals = __riscv_vmerge_vvm_i32m1(vth, vvals_raw, m, vl);

        int64_t coeffs[vl];
        for (size_t j = 0; j < vl; ++j) {
            coeffs[j] = 0;
        }
        for (int j = 0; j < chunk; ++j) {
            int cur_i = i + j;
            coeff = (coeff * (long long)(n - cur_i)) / (long long)(cur_i + 1);
            coeffs[j] = (int64_t)coeff;
        }

        vint64m2_t vcoeff = __riscv_vle64_v_i64m2((const int64_t *)coeffs, vl);
        vint64m2_t vval64 = __riscv_vsext_vf2_i64m2(vvals, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vvals, threshold, vl);
        vint32m1_t vbit = __riscv_vand_vx_i32m1(vvals, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vbit, 0, vl);

        vint64m2_t term_lt = __riscv_vsub_vx_i64m2(vval64, (int64_t)threshold, vl);
        vint64m2_t term_mul = __riscv_vmul_vv_i64m2(vval64, vcoeff, vl);
        vint64m2_t term_gt = __riscv_vmerge_vvm_i64m2(vval64, term_mul, m_even, vl);
        vint64m2_t term = __riscv_vmerge_vvm_i64m2(term_lt, term_gt, m_gt, vl);

        vsum = __riscv_vadd_vv_i64m2(vsum, term, vl);
        i += chunk;

        long long next_idx = (long long)idx + (long long)chunk * (long long)stride;
        idx = (int)(next_idx % (long long)n);
    }

    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vl);
    *result = (long long)__riscv_vmv_x_s_i64m1_i64(red);
    return 0;
}
