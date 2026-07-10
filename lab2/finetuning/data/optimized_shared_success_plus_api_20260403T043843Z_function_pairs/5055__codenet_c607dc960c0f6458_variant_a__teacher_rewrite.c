/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5055
 * Dataset record id: teacher::codenet_c607dc960c0f6458_variant_a::grounded_direct_v1
 * sample_id: codenet_c607dc960c0f6458_variant_a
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
int reverse_stride_threshold_pack(const int *src, int n, int stride, int threshold, int *dst, int *sum_out) {
    int write_pos = 0;
    int sum = 0;

    if (n <= 0 || stride <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int rev_index = (n - 1 - i) * stride;
        int value = *(src + rev_index);

        if (value >= threshold) {
            int adjusted = value - threshold;
            *(dst + write_pos) = adjusted;
            sum += adjusted;
            write_pos++;
        } else if ((i & 1) == 0) {
            int adjusted = threshold - value;
            *(dst + write_pos) = -adjusted;
            sum -= adjusted;
            write_pos++;
        }
    }

    if (sum_out) {
        *sum_out = sum;
    }

    return write_pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_stride_threshold_pack(const int *src, int n, int stride, int threshold, int *dst, int *sum_out)
{
    int write_pos = 0;

    if (n <= 0 || stride <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    ptrdiff_t byte_stride = -((ptrdiff_t)stride * (ptrdiff_t)sizeof(int));
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int *base = src + (ptrdiff_t)(n - 1 - i) * (ptrdiff_t)stride;

        vint32m1_t vsrc = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t vadj = __riscv_vsub_vx_i32m1(vsrc, threshold, vl);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vsrc, threshold, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(__riscv_vand_vx_u32m1(vidx, 1, vl), 0, vl);
        vbool32_t m_write = __riscv_vmor_mm_b32(m_even, m_ge, vl);

        vsum =
            __riscv_vadd_vv_i32m1(vsum,
                                  __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vadj, m_write, vl),
                                  vl);

        size_t count = (size_t)__riscv_vcpop_m_b32(m_write, vl);
        if (count) {
            vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vadj, m_write, vl);
            __riscv_vse32_v_i32m1(dst + write_pos, vpack, count);
            write_pos += (int)count;
        }

        i += (int)vl;
    }

    if (sum_out) {
        vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(
            vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        *sum_out = __riscv_vmv_x_s_i32m1_i32(vsum_red);
    }

    return write_pos;
}
