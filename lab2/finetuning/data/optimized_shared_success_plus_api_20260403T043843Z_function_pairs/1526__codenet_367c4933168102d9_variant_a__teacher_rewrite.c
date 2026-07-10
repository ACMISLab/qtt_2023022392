/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1526
 * Dataset record id: teacher::codenet_367c4933168102d9_variant_a::grounded_direct_v1
 * sample_id: codenet_367c4933168102d9_variant_a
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
int evaluate_strided_alignment(const int *ref, const int *obs, int n, int stride, int window, int *exact_hits, int *window_hits) {
    int mismatch_sum = 0;
    *exact_hits = 0;
    *window_hits = 0;

    if (stride <= 0) {
        stride = 1;
    }
    if (window < 1) {
        window = 1;
    }

    for (int i = 0; i < n; ++i) {
        const int *ref_i = ref + i * stride;
        const int *obs_i = obs + i * stride;
        int rv = *ref_i;
        int ov = *obs_i;

        int diff = rv - ov;
        mismatch_sum += (diff >= 0) ? diff : -diff;

        if (rv == ov) {
            (*exact_hits)++;
            continue;
        }

        int left = i - window;
        int right = i + window;
        if (left < 0) {
            left = 0;
        }
        if (right >= n) {
            right = n - 1;
        }

        int found_near = 0;
        for (int j = left; j <= right; ++j) {
            if (j == i) {
                continue;
            }
            if (ov == ref[j * stride]) {
                found_near = 1;
                break;
            }
        }

        if (found_near) {
            (*window_hits)++;
        } else if ((i & 1) == 0 && ov < rv) {
            mismatch_sum += rv - ov;
        }
    }

    return mismatch_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_strided_alignment(const int *ref, const int *obs, int n, int stride, int window, int *exact_hits, int *window_hits)
{
    int mismatch_sum = 0;
    *exact_hits = 0;
    *window_hits = 0;

    if (stride <= 0) {
        stride = 1;
    }
    if (window < 1) {
        window = 1;
    }

    if (n <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    vuint32m1_t vhits = __riscv_vmv_v_x_u32m1(0u, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *ref_base = (const int32_t *)(ref + (ptrdiff_t)i * (ptrdiff_t)stride);
        const int32_t *obs_base = (const int32_t *)(obs + (ptrdiff_t)i * (ptrdiff_t)stride);

        vint32m1_t vref = __riscv_vlse32_v_i32m1(ref_base, byte_stride, vl);
        vint32m1_t vobs = __riscv_vlse32_v_i32m1(obs_base, byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vref, vobs, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);
        vint64m2_t vabs64 = __riscv_vsext_vf2_i64m2(vabs, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, vabs64, vl);

        vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(vref, vobs, vl);
        vhits = __riscv_vadd_vx_u32m1_m(meq, vhits, 1u, vl);

        i += (int)vl;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
    mismatch_sum = (int)__riscv_vmv_x_s_i64m1_i64(vsum_red);

    vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0u, 1);
    vuint32m1_t vhits_red = __riscv_vredsum_vs_u32m1_u32m1(vhits, vzero_u32, vlmax);
    *exact_hits = (int)__riscv_vmv_x_s_u32m1_u32(vhits_red);

    for (int i = 0; i < n; ++i) {
        int rv = ref[(ptrdiff_t)i * (ptrdiff_t)stride];
        int ov = obs[(ptrdiff_t)i * (ptrdiff_t)stride];

        if (rv == ov) {
            continue;
        }

        int left = i - window;
        int right = i + window;
        if (left < 0) {
            left = 0;
        }
        if (right >= n) {
            right = n - 1;
        }

        int found_near = 0;
        for (int j = left; j <= right; ++j) {
            if (j == i) {
                continue;
            }
            if (ov == ref[(ptrdiff_t)j * (ptrdiff_t)stride]) {
                found_near = 1;
                break;
            }
        }

        if (found_near) {
            (*window_hits)++;
        } else if (((i & 1) == 0) && (ov < rv)) {
            mismatch_sum += rv - ov;
        }
    }

    return mismatch_sum;
}
