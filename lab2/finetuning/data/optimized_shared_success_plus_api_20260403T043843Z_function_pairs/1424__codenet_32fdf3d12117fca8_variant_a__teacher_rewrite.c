/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1424
 * Dataset record id: teacher::codenet_32fdf3d12117fca8_variant_a::grounded_direct_v1
 * sample_id: codenet_32fdf3d12117fca8_variant_a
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
int max_stride_conditional_gain(const int *a, int n, int stride) {
    if (a == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int prefix = 0;
    int min_prefix = 0;
    int best = a[0];
    int prev = a[0];

    for (int i = 0; i < n; ++i) {
        int v = *(a + i * stride);
        int gain = v;

        if (i > 0) {
            if (v >= prev) {
                gain += v - prev;
            } else {
                gain -= (prev - v + 1) / 2;
            }

            if ((i & 1) && v < 0) {
                gain += v / 3;
            }
        }

        prefix += gain;

        if (prefix - min_prefix > best) {
            best = prefix - min_prefix;
        }
        if (prefix < min_prefix) {
            min_prefix = prefix;
        }

        prev = v;
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_stride_conditional_gain(const int *a, int n, int stride)
{
    if (a == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)a;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int prefix = 0;
    int min_prefix = 0;

    int first = *(a + 0 * stride);
    int best = first;
    int prev = first;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vv = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vint32m1_t vprev_fill = __riscv_vmv_v_x_i32m1((int32_t)prev, vl);
        vint32m1_t vprev = __riscv_vslideup_vx_i32m1(vprev_fill, vv, 1, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t midx_gt0 = __riscv_vmsne_vx_u32m1_b32(vidx, 0, vl);

        vuint32m1_t vidx1 = __riscv_vand_vx_u32m1(vidx, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vidx1, 0, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
        vbool32_t mextra = __riscv_vmand_mm_b32(midx_gt0, modd, vl);
        mextra = __riscv_vmand_mm_b32(mextra, mneg, vl);

        vbool32_t mge = __riscv_vmsge_vv_i32m1_b32(vv, vprev, vl);

        vint32m1_t diff = __riscv_vsub_vv_i32m1(vprev, vv, vl);
        vint32m1_t diff1 = __riscv_vadd_vx_i32m1(diff, 1, vl);
        vint32m1_t half = __riscv_vsra_vx_i32m1(diff1, 1, vl);
        vint32m1_t gain_lt = __riscv_vsub_vv_i32m1(vv, half, vl);

        vint32m1_t twov = __riscv_vadd_vv_i32m1(vv, vv, vl);
        vint32m1_t gain_ge = __riscv_vsub_vv_i32m1(twov, vprev, vl);

        vint32m1_t gain_adj = __riscv_vmerge_vvm_i32m1(gain_lt, gain_ge, mge, vl);
        vint32m1_t gain = __riscv_vmerge_vvm_i32m1(vv, gain_adj, midx_gt0, vl);

        vint32m1_t vdiv3 = __riscv_vdiv_vx_i32m1(vv, 3, vl);
        vint32m1_t gain_plus = __riscv_vadd_vv_i32m1(gain, vdiv3, vl);
        gain = __riscv_vmerge_vvm_i32m1(gain, gain_plus, mextra, vl);

        vint32m1_t scan = gain;
        vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(zero, scan, offset, vl);
            scan = __riscv_vadd_vv_i32m1(scan, shifted, vl);
        }

        vint32m1_t vpref = __riscv_vadd_vx_i32m1(scan, (int32_t)prefix, vl);

        vint32m1_t vrunmin = vpref;
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(2147483647, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vinf, vrunmin, offset, vl);
            vrunmin = __riscv_vmin_vv_i32m1(vrunmin, shifted, vl);
        }

        vint32m1_t vminpref = __riscv_vmv_v_x_i32m1((int32_t)min_prefix, vl);
        vint32m1_t vmin_excl = __riscv_vslideup_vx_i32m1(vminpref, vrunmin, 1, vl);
        vmin_excl = __riscv_vmin_vv_i32m1(vmin_excl, vminpref, vl);

        vint32m1_t vcand = __riscv_vsub_vv_i32m1(vpref, vmin_excl, vl);
        vint32m1_t vbest_init = __riscv_vmv_v_x_i32m1((int32_t)best, vl);
        vint32m1_t vred_best = __riscv_vredmax_vs_i32m1_i32m1(vcand, vbest_init, vl);
        best = __riscv_vmv_x_s_i32m1_i32(vred_best);

        prefix = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vpref, vl - 1, vl));
        int min_block = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vrunmin, vl - 1, vl));
        if (min_block < min_prefix) {
            min_prefix = min_block;
        }

        prev = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vv, vl - 1, vl));

        i += (int)vl;
    }

    return best;
}
