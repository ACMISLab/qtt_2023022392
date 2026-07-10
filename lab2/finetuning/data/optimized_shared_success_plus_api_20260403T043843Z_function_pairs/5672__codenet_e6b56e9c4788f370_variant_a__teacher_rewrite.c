/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5672
 * Dataset record id: teacher::codenet_e6b56e9c4788f370_variant_a::grounded_direct_v1
 * sample_id: codenet_e6b56e9c4788f370_variant_a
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
int scan_stride_reduce_update(const int *src, int *dst, int n, int stride, int threshold, int *reduced_sum) {
    if (!src || !dst || !reduced_sum || n <= 0 || stride <= 0) {
        return 0;
    }

    int write_count = 0;
    int sum = 0;
    int step = 0;

    for (int i = 0; i < n; i += stride) {
        int v = src[i];
        if (v > threshold) {
            int adjusted = v - threshold;
            dst[write_count] = adjusted;
            sum += adjusted;
            write_count++;
        } else if ((step & 1) == 0) {
            sum -= v;
        } else {
            sum += v;
        }
        step++;
    }

    for (int i = 1; i < write_count; ++i) {
        dst[i] += dst[i - 1];
    }

    *reduced_sum = sum;
    return write_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_stride_reduce_update(const int *src, int *dst, int n, int stride, int threshold, int *reduced_sum)
{
    if (!src || !dst || !reduced_sum || n <= 0 || stride <= 0) {
        return 0;
    }

    int write_count = 0;
    int sum = 0;

    int count = (n + stride - 1) / stride;
    if (count <= 0) {
        *reduced_sum = 0;
        return 0;
    }

    int force_scalar = 0;
    {
        uintptr_t src_start = (uintptr_t)src;
        uintptr_t src_end = (uintptr_t)(src + (ptrdiff_t)(count - 1) * (ptrdiff_t)stride + 1);
        uintptr_t dst_start = (uintptr_t)dst;
        uintptr_t dst_end = (uintptr_t)(dst + count);
        if (!(dst_end <= src_start || src_end <= dst_start)) {
            force_scalar = 1;
        }
    }

    if (force_scalar) {
        int step = 0;
        for (int i = 0; i < n; i += stride) {
            int v = src[i];
            if (v > threshold) {
                int adjusted = v - threshold;
                dst[write_count] = adjusted;
                sum += adjusted;
                write_count++;
            } else if ((step & 1) == 0) {
                sum -= v;
            } else {
                sum += v;
            }
            step++;
        }
    } else {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vsum_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int step = 0;
        int i = 0;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

            const int32_t *base = (const int32_t *)src + (ptrdiff_t)i * (ptrdiff_t)stride;
            vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

            vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(vs, (int32_t)threshold, vl);
            vint32m1_t adjusted = __riscv_vsub_vx_i32m1(vs, (int32_t)threshold, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vid_lsb = __riscv_vand_vx_u32m1(vid, 1u, vl);
            vbool32_t odd_lane = __riscv_vmsne_vx_u32m1_b32(vid_lsb, 0u, vl);

            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t sign = __riscv_vmerge_vxm_i32m1(ones, -1, odd_lane, vl);
            if (step & 1) {
                sign = __riscv_vneg_v_i32m1(sign, vl);
            }

            vint32m1_t else_contrib = __riscv_vmul_vv_i32m1(vs, sign, vl);
            vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(else_contrib, adjusted, gt, vl);
            vsum_acc = __riscv_vadd_vv_i32m1(vsum_acc, contrib, vl);

            size_t out_cnt = (size_t)__riscv_vcpop_m_b32(gt, vl);
            if (out_cnt) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(adjusted, gt, vl);
                size_t vl_out = __riscv_vsetvl_e32m1(out_cnt);
                __riscv_vse32_v_i32m1((int32_t *)(dst + write_count), packed, vl_out);
                write_count += (int)out_cnt;
            }

            i += (int)vl;
            step += (int)vl;
        }

        size_t vlr = __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vlr);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum_acc, zero, vlr);
        int32_t sum_out = 0;
        __riscv_vse32_v_i32m1(&sum_out, red, 1);
        sum = (int)sum_out;
    }

    for (int i = 1; i < write_count; ++i) {
        dst[i] += dst[i - 1];
    }

    *reduced_sum = sum;
    return write_count;
}
