/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4387
 * Dataset record id: teacher::codenet_a9711e5bdec38d5d_variant_a::grounded_direct_v1
 * sample_id: codenet_a9711e5bdec38d5d_variant_a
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
int transform_compact_stride(int *data, int n, int stride, int pivot)
{
    int write = 0;
    int acc = 0;
    int i;

    if (data == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    for (i = 0; i < n; i += stride) {
        int x = data[i];
        acc += x;
        if (x > pivot) {
            data[write++] = x - pivot;
        } else if (((i / stride) % 3 == 1) && x < 0) {
            data[write++] = -x;
        }
    }

    for (i = write; i < n; ++i) {
        data[i] = acc - (i - write);
    }

    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int transform_compact_stride(int *data, int n, int stride, int pivot)
{
    int write = 0;
    if (data == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));

        vint32m1_t vs =
            __riscv_vlse32_v_i32m1((const int32_t *)(data + (ptrdiff_t)k * (ptrdiff_t)stride), byte_stride, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);

        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vs, pivot, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        vbool32_t mle = __riscv_vmsle_vx_i32m1_b32(vs, pivot, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
        vuint32m1_t vmod = __riscv_vremu_vx_u32m1(vidx, 3u, vl);
        vbool32_t mmod1 = __riscv_vmseq_vx_u32m1_b32(vmod, 1u, vl);

        vbool32_t m2 = __riscv_vmand_mm_b32(mle, mneg, vl);
        m2 = __riscv_vmand_mm_b32(m2, mmod1, vl);
        vbool32_t msel = __riscv_vmor_mm_b32(mgt, m2, vl);

        vint32m1_t vgt = __riscv_vsub_vx_i32m1(vs, pivot, vl);
        vint32m1_t vng = __riscv_vneg_v_i32m1(vs, vl);
        vint32m1_t vgt_sel = __riscv_vmerge_vxm_i32m1(vgt, 0, mgt, vl);
        vint32m1_t vng_sel = __riscv_vmerge_vxm_i32m1(vng, 0, m2, vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(vgt_sel, vng_sel, vl);

        size_t out_vl = __riscv_vcpop_m_b32(msel, vl);
        if (out_vl) {
            vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vout, msel, vl);
            size_t vl_store = __riscv_vsetvl_e32m1(out_vl);
            __riscv_vse32_v_i32m1((int32_t *)(data + write), vpack, vl_store);
            write += (int)out_vl;
        }

        k += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int acc = __riscv_vmv_x_s_i32m1_i32(vred);

    int base = acc + write;
    for (int i = write; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vint32m1_t vi = __riscv_vreinterpret_v_u32m1_i32m1(vidx);
        vint32m1_t vbase = __riscv_vmv_v_x_i32m1(base, vl);
        vint32m1_t vval = __riscv_vsub_vv_i32m1(vbase, vi, vl);
        __riscv_vse32_v_i32m1((int32_t *)(data + i), vval, vl);
        i += (int)vl;
    }

    return write;
}
