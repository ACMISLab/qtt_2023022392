/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1034
 * Dataset record id: teacher::codenet_24c712caf57611aa_variant_a::grounded_direct_v1
 * sample_id: codenet_24c712caf57611aa_variant_a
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
int backscan_strided_reduce(const int *src, int n, int stride, int threshold, int *selected, int *reduction)
{
    if (n <= 0 || stride <= 0) {
        *reduction = 0;
        return 0;
    }

    int i = n - 1;
    int out = 0;
    int acc = 0;
    const int *p = src + (n - 1) * stride;

    while (i >= 0) {
        int v = *p;
        if (v >= threshold) {
            int w = v - (i & 1);
            selected[out] = w;
            acc += w;
            out++;
        } else if ((i & 1) == 0) {
            acc += v;
        } else {
            acc -= v;
        }

        p -= stride;
        i--;
    }

    *reduction = acc;
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int backscan_strided_reduce(const int *src, int n, int stride, int threshold, int *selected, int *reduction)
{
    if (n <= 0 || stride <= 0) {
        *reduction = 0;
        return 0;
    }

    int out = 0;
    int i = n - 1;
    ptrdiff_t neg_byte_stride = -((ptrdiff_t)stride * (ptrdiff_t)sizeof(int));

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i >= 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(i + 1));
        vint32m1_t v = __riscv_vlse32_v_i32m1(
            (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride), neg_byte_stride, vl);

        vbool32_t msel = __riscv_vmsge_vx_i32m1_b32(v, (int32_t)threshold, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1, vl);
        if (i & 1) {
            vpar = __riscv_vxor_vx_u32m1(vpar, 1, vl);
        }
        vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vpar, 0, vl);

        vint32m1_t vpar_i = __riscv_vmv_v_x_i32m1(0, vl);
        vpar_i = __riscv_vmerge_vvm_i32m1(vpar_i, __riscv_vmv_v_x_i32m1(1, vl), modd, vl);

        vint32m1_t w = __riscv_vsub_vv_i32m1(v, vpar_i, vl);
        vint32m1_t vsigned = __riscv_vmerge_vvm_i32m1(v, __riscv_vneg_v_i32m1(v, vl), modd, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vsigned, w, msel, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);

        size_t nsel = __riscv_vcpop_m_b32(msel, vl);
        if (nsel) {
            vint32m1_t vcmp = __riscv_vcompress_vm_i32m1(w, msel, vl);
            size_t vlst = __riscv_vsetvl_e32m1(nsel);
            __riscv_vse32_v_i32m1((int32_t *)(selected + out), vcmp, vlst);
            out += (int)nsel;
        }

        i -= (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    *reduction = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return out;
}
