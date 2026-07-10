/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0366
 * Dataset record id: teacher::codenet_052dddd2c6f2a724_variant_a::grounded_direct_v1
 * sample_id: codenet_052dddd2c6f2a724_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int strided_mismatch_accumulate(const int *observed, const int *expected, int *penalty, int n, int stride) {
    int i = 0;
    int total = 0;

    if (n <= 0 || stride <= 0) {
        return 0;
    }

    while (i < n) {
        int diff = observed[i] - expected[i];
        if (diff < 0) {
            diff = -diff;
        }

        if (diff != 0) {
            penalty[i] += diff;
            total += diff;
        } else if ((i & 1) == 0) {
            penalty[i] -= 1;
            total -= 1;
        }

        i += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_mismatch_accumulate(const int *observed, const int *expected, int *penalty, int n, int stride)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, 1);

    if (stride == 1) {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

            vint32m1_t vobs = __riscv_vle32_v_i32m1(observed + i, vl);
            vint32m1_t vexp = __riscv_vle32_v_i32m1(expected + i, vl);
            vint32m1_t vpen = __riscv_vle32_v_i32m1(penalty + i, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vobs, vexp, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
            vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);

            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vabs, 0, vl);
            vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vabs, 0, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
            vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vindex, 1u, vl);
            vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vlsb, 0u, vl);
            vbool32_t mzero_even = __riscv_vmand_mm_b32(mzero, meven, vl);

            vint32m1_t vpen_add = __riscv_vadd_vv_i32m1(vpen, vabs, vl);
            vint32m1_t vpen_sub1 = __riscv_vadd_vx_i32m1(vpen, -1, vl);

            vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vpen, vpen_add, mnz, vl);
            vnew = __riscv_vmerge_vvm_i32m1(vnew, vpen_sub1, mzero_even, vl);
            __riscv_vse32_v_i32m1(penalty + i, vnew, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, vabs, mnz, vl);
            vint32m1_t vminus1 = __riscv_vmv_v_x_i32m1(-1, vl);
            vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vminus1, mzero_even, vl);
            vsum = __riscv_vwredsum_vs_i32m1_i64m1(vcontrib, vsum, vl);

            i += (int)vl;
        }
    } else {
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const int stride_even = ((stride & 1) == 0);
        int total_steps = ((n - 1) / stride) + 1;
        int step = 0;

        while (step < total_steps) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total_steps - step));

            ptrdiff_t base = (ptrdiff_t)step * (ptrdiff_t)stride;
            const int *pobs = observed + base;
            const int *pexp = expected + base;
            int *ppen = penalty + base;

            vint32m1_t vobs = __riscv_vlse32_v_i32m1(pobs, byte_stride, vl);
            vint32m1_t vexp = __riscv_vlse32_v_i32m1(pexp, byte_stride, vl);
            vint32m1_t vpen = __riscv_vlse32_v_i32m1(ppen, byte_stride, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vobs, vexp, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
            vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);

            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vabs, 0, vl);
            vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vabs, 0, vl);

            vbool32_t mzero_even;
            if (stride_even) {
                mzero_even = mzero;
            } else {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)step, vl);
                vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vk, 1u, vl);
                vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vlsb, 0u, vl);
                mzero_even = __riscv_vmand_mm_b32(mzero, meven, vl);
            }

            vint32m1_t vpen_add = __riscv_vadd_vv_i32m1(vpen, vabs, vl);
            vint32m1_t vpen_sub1 = __riscv_vadd_vx_i32m1(vpen, -1, vl);

            vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vpen, vpen_add, mnz, vl);
            vnew = __riscv_vmerge_vvm_i32m1(vnew, vpen_sub1, mzero_even, vl);
            __riscv_vsse32_v_i32m1(ppen, byte_stride, vnew, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vzero, vabs, mnz, vl);
            vint32m1_t vminus1 = __riscv_vmv_v_x_i32m1(-1, vl);
            vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vminus1, mzero_even, vl);
            vsum = __riscv_vwredsum_vs_i32m1_i64m1(vcontrib, vsum, vl);

            step += (int)vl;
        }
    }

    int64_t partial[1];
    __riscv_vse64_v_i64m1(partial, vsum, 1);
    return (int)partial[0];
}
