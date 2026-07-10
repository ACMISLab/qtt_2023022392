/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2630
 * Dataset record id: teacher::codenet_5fe60e2ba2ddb689_variant_a::grounded_direct_v1
 * sample_id: codenet_5fe60e2ba2ddb689_variant_a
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
long long max_stride_adjusted_run(const int *data, int n, int stride, int loss_scale) {
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (loss_scale < 1) {
        loss_scale = 1;
    }

    long long best = 0;
    long long run = 0;

    for (int i = 0; i < n; i += stride) {
        long long v = (long long)*(data + i);
        long long delta = (v >= 0) ? v : v * (long long)loss_scale;

        if (run + delta < 0) {
            run = 0;
        } else {
            run += delta;
            if (run > best) {
                best = run;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_stride_adjusted_run(const int *data, int n, int stride, int loss_scale)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (loss_scale < 1) {
        loss_scale = 1;
    }

    long long best = 0;
    long long run = 0;
    const int m = (n - 1) / stride + 1;
    const ptrdiff_t data_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int idx = 0;
    while (idx < m) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - idx));

        const int32_t *base = (const int32_t *)(data + (size_t)idx * (size_t)stride);
        vint32m1_t v32 = __riscv_vlse32_v_i32m1(base, data_byte_stride, vl);
        vint64m2_t v = __riscv_vwadd_vx_i64m2(v32, 0, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(v, 0, vl);
        vint64m2_t vscaled = __riscv_vmul_vx_i64m2(v, (int64_t)loss_scale, vl);
        vint64m2_t delta = __riscv_vmerge_vvm_i64m2(v, vscaled, mneg, vl);

        vint64m2_t p = delta;
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint64m2_t shifted = p;
            for (size_t s = 0; s < shift; ++s) {
                shifted = __riscv_vslide1up_vx_i64m2(shifted, 0, vl);
            }
            p = __riscv_vadd_vv_i64m2(p, shifted, vl);
        }

        vint64m2_t q = __riscv_vslide1up_vx_i64m2(p, 0, vl);

        vint64m2_t minpref = q;
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint64m2_t shifted = minpref;
            for (size_t s = 0; s < shift; ++s) {
                shifted = __riscv_vslide1up_vx_i64m2(shifted, 0, vl);
            }
            minpref = __riscv_vmin_vv_i64m2(minpref, shifted, vl);
        }

        vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t diff = __riscv_vsub_vv_i64m2(p, minpref, vl);
        diff = __riscv_vmax_vv_i64m2(diff, vzero, vl);

        vint64m1_t vzero_red = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t totalv = __riscv_vredsum_vs_i64m2_i64m1(delta, vzero_red, vl);
        int64_t total = __riscv_vmv_x_s_i64m1_i64(totalv);

        vint64m1_t maxprefv = __riscv_vredmax_vs_i64m2_i64m1(p, vzero_red, vl);
        int64_t pref = __riscv_vmv_x_s_i64m1_i64(maxprefv);

        vint64m1_t best0v = __riscv_vredmax_vs_i64m2_i64m1(diff, vzero_red, vl);
        int64_t best0 = __riscv_vmv_x_s_i64m1_i64(best0v);

        vint64m1_t minpv = __riscv_vredmin_vs_i64m2_i64m1(q, vzero_red, vl);
        int64_t minp = __riscv_vmv_x_s_i64m1_i64(minpv);

        int64_t suff0 = total - minp;
        if (suff0 < 0) {
            suff0 = 0;
        }

        const long long run0 = run;
        long long cand_best = run0 + (long long)pref;
        if (cand_best < (long long)best0) {
            cand_best = (long long)best0;
        }
        if (cand_best > best) {
            best = cand_best;
        }

        long long run_next = run0 + (long long)total;
        if (run_next < (long long)suff0) {
            run_next = (long long)suff0;
        }
        if (run_next < 0) {
            run_next = 0;
        }
        run = run_next;

        idx += (int)vl;
    }

    return best;
}
