/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6546
 * Dataset record id: teacher::codenet_1f711754d5642bf2_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1f711754d5642bf2_variant_a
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
int transform_reduce_stride(const int *used, const int *a, int *out, int n, int stride, int clamp) {
    if (!used || !a || !out || n <= 0 || stride <= 0) return 0;

    int pivot = 0;
    int has_pivot = 0;
    for (int i = 0; i < n; ++i) {
        if (used[i] == 0) {
            pivot = *(a + i * stride);
            has_pivot = 1;
            break;
        }
    }

    if (!has_pivot) {
        for (int i = 0; i < n; ++i) {
            out[i] = 0;
        }
        return 0;
    }

    int sum = 0;
    for (int i = 0; i < n; ++i) {
        int x = *(a + i * stride);
        int v;

        if (used[i] == 0) {
            v = (x >= pivot) ? (x - pivot) : (pivot - x);
        } else if ((i % 3) == 0) {
            v = x + pivot / 3;
        } else {
            v = x - pivot / 4;
        }

        if (v > clamp) {
            v = clamp;
        } else if (v < -clamp) {
            v = -clamp;
        }

        out[i] = v;
        sum += v;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int transform_reduce_stride(const int *used, const int *a, int *out, int n, int stride, int clamp)
{
    if (!used || !a || !out || n <= 0 || stride <= 0) return 0;

    int pivot = 0;
    int has_pivot = 0;
    for (int i = 0; i < n; ++i) {
        if (used[i] == 0) {
            pivot = *(a + i * stride);
            has_pivot = 1;
            break;
        }
    }

    if (!has_pivot) {
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out + i, z, vl);
            i += (int)vl;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int pivot_div3 = pivot / 3;
    int pivot_div4 = pivot / 4;
    int neg_clamp = -clamp;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vlse32_v_i32m1(a + i * stride, byte_stride, vl);
        vint32m1_t vused = __riscv_vle32_v_i32m1(used + i, vl);

        vbool32_t mused0 = __riscv_vmseq_vx_i32m1_b32(vused, 0, vl);

        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vx, pivot, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vdiff, vl);
        vint32m1_t vabsdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vindex, 3u, vl);
        vbool32_t mmod0 = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);

        vint32m1_t vadd = __riscv_vadd_vx_i32m1(vx, pivot_div3, vl);
        vint32m1_t vsub = __riscv_vsub_vx_i32m1(vx, pivot_div4, vl);
        vint32m1_t vnonzero = __riscv_vmerge_vvm_i32m1(vsub, vadd, mmod0, vl);

        vint32m1_t v = __riscv_vmerge_vvm_i32m1(vnonzero, vabsdiff, mused0, vl);

        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(v, clamp, vl);
        vint32m1_t v1 = __riscv_vmerge_vxm_i32m1(v, clamp, mgt, vl);

        vbool32_t mlt_raw = __riscv_vmslt_vx_i32m1_b32(v, neg_clamp, vl);
        vbool32_t mnot_gt = __riscv_vmnot_m_b32(mgt, vl);
        vbool32_t mlt = __riscv_vmand_mm_b32(mlt_raw, mnot_gt, vl);
        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(v1, neg_clamp, mlt, vl);

        __riscv_vse32_v_i32m1(out + i, vout, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);
        i += (int)vl;
    }

    vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vtot);
}
