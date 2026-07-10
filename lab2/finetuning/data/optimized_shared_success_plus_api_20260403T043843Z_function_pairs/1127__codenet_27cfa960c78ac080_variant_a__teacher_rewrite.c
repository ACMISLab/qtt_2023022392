/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1127
 * Dataset record id: teacher::codenet_27cfa960c78ac080_variant_a::grounded_direct_v1
 * sample_id: codenet_27cfa960c78ac080_variant_a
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
int strided_peak_gap_reduce(const int *a, int n, int stride, int cap) {
    if (a == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int peak = a[0];
    int total = 0;

    for (int i = 1; i < n; ++i) {
        int v = a[i * stride];
        if (v > peak) {
            total += v - peak;
            peak = v;
        } else {
            int gap = peak - v;
            total += (gap > cap) ? cap : gap;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_peak_gap_reduce(const int *a, int n, int stride, int cap)
{
    if (a == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (n <= 1) {
        return 0;
    }

    int peak = a[0];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m8((size_t)(n - 1));
    vint32m8_t vsum = __riscv_vmv_v_x_i32m8(0, vlmax);
    int last_buf[vlmax];

    for (int i = 1; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));

        const vint32m8_t v = __riscv_vlse32_v_i32m8(a + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        // Compute inclusive prefix max, seeded with the incoming scalar `peak`.
        vint32m8_t pref = __riscv_vmax_vv_i32m8(v, __riscv_vmv_v_x_i32m8(peak, vl), vl);
        const vint32m8_t vmin = __riscv_vmv_v_x_i32m8((-2147483647 - 1), vl);
        for (size_t step = 1; step < vl; step <<= 1) {
            vint32m8_t shifted = __riscv_vslideup_vx_i32m8(vmin, pref, step, vl);
            pref = __riscv_vmax_vv_i32m8(pref, shifted, vl);
        }

        // Peak-before-each-element (lane0 uses incoming `peak`).
        const vint32m8_t prev = __riscv_vslide1up_vx_i32m8(pref, peak, vl);

        const vbool4_t m_new = __riscv_vmslt_vv_i32m8_b4(prev, v, vl); // v > prev

        const vint32m8_t inc = __riscv_vsub_vv_i32m8(v, prev, vl);
        const vint32m8_t gap = __riscv_vsub_vv_i32m8(prev, v, vl);
        const vint32m8_t gapcap = __riscv_vmin_vx_i32m8(gap, cap, vl);
        const vint32m8_t contrib = __riscv_vmerge_vvm_i32m8(gapcap, inc, m_new, vl);

        vsum = __riscv_vadd_vv_i32m8(vsum, contrib, vl);

        // Update scalar peak for the next chunk using the last prefix-max lane.
        __riscv_vse32_v_i32m8(last_buf, pref, vl);
        peak = last_buf[vl - 1];

        i += (int)vl;
    }

    const vint32m1_t vtotal = __riscv_vredsum_vs_i32m8_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vtotal);
}
