/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3303
 * Dataset record id: teacher::codenet_7d6ccf64084d85f6_variant_a::grounded_direct_v1
 * sample_id: codenet_7d6ccf64084d85f6_variant_a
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
int build_stride_prefix_under_limit(const int *input, int n, int start, int stride, int limit, int *prefix_out) {
    if (input == 0 || prefix_out == 0 || n <= 0 || stride <= 0) return 0;
    if (start < 0 || start >= n || limit < 0) return 0;

    for (int i = 0; i < n; ++i) {
        prefix_out[i] = 0;
    }

    int sum = 0;
    int used = 0;
    for (int i = start; i < n; i += stride) {
        int v = *(input + i);
        if (v <= 0) {
            continue;
        }
        if (sum + v > limit) {
            break;
        }
        sum += v;
        prefix_out[i] = sum;
        ++used;
        if (sum == limit) {
            break;
        }
    }

    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_prefix_under_limit(const int *input, int n, int start, int stride, int limit, int *prefix_out)
{
    if (input == 0 || prefix_out == 0 || n <= 0 || stride <= 0) return 0;
    if (start < 0 || start >= n || limit < 0) return 0;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(prefix_out + i, vzero, vl);
        i += (int)vl;
    }

    int sum = 0;
    int used = 0;
    int count = (n - start + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int processed = 0;

    while (processed < count && sum < limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
        ptrdiff_t base_off = (ptrdiff_t)start + (ptrdiff_t)processed * (ptrdiff_t)stride;
        const int32_t *in_base = (const int32_t *)(input + base_off);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(in_base, byte_stride, vl);

        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vs, mpos, vl);

        vint32m1_t scan = vadd;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, scan, off, vl);
            scan = __riscv_vadd_vv_i32m1(scan, shifted, vl);
        }

        vint32m1_t vbase = __riscv_vmv_v_x_i32m1(sum, vl);
        vint32m1_t vrun = __riscv_vadd_vv_i32m1(scan, vbase, vl);

        vbool32_t mover_raw = __riscv_vmsgt_vx_i32m1_b32(vrun, limit, vl);
        vbool32_t mover = __riscv_vmand_mm_b32(mover_raw, mpos, vl);
        vbool32_t meq_raw = __riscv_vmseq_vx_i32m1_b32(vrun, limit, vl);
        vbool32_t meq = __riscv_vmand_mm_b32(meq_raw, mpos, vl);

        long idx_over = __riscv_vfirst_m_b32(mover, vl);
        long idx_eq = __riscv_vfirst_m_b32(meq, vl);

        int stop = 0;
        size_t lanes = vl;
        if (idx_eq >= 0 && (idx_over < 0 || idx_eq < idx_over)) {
            lanes = (size_t)idx_eq + 1;
            stop = 1;
        } else if (idx_over >= 0) {
            lanes = (size_t)idx_over;
            stop = 1;
        }

        if (lanes != 0) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t mprefix = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)lanes, vl);
            vbool32_t mstore = __riscv_vmand_mm_b32(mpos, mprefix, vl);
            int32_t *out_base = (int32_t *)(prefix_out + base_off);
            __riscv_vsse32_v_i32m1_m(mstore, out_base, byte_stride, vrun, vl);
            used += (int)__riscv_vcpop_m_b32(mstore, vl);

            vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vrun, lanes - 1, vl);
            sum = __riscv_vmv_x_s_i32m1_i32(vlast);
        }

        processed += (int)vl;
        if (stop) {
            break;
        }
    }

    return used;
}
