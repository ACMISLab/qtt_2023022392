/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6681
 * Dataset record id: teacher::codenet_23d6713af955351f_variant_a::grounded_direct_v1
 * sample_id: codenet_23d6713af955351f_variant_a
 * split: val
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
int stride_filter_reduce(const int *src, int n, int stride, int pivot, int *dst, int *dst_len)
{
    if (src == 0 || dst == 0 || dst_len == 0 || n <= 0 || stride <= 0) {
        if (dst_len != 0) {
            *dst_len = 0;
        }
        return 0;
    }

    int limit = pivot >= 0 ? pivot : -pivot;
    int out = 0;
    long long checksum = 0;

    for (int i = 0; i < n; i += stride) {
        int value = src[i] - pivot;
        if (value >= 0) {
            int *slot = dst + out;
            *slot = value;
            if (out > 0 && *slot < dst[out - 1]) {
                *slot = (dst[out - 1] + *slot) / 2;
            }
            checksum += (long long)(out + 1) * (*slot + i);
            out++;
        }
    }

    for (int i = 1; i < out; ++i) {
        int gap = dst[i] - dst[i - 1];
        if (gap > limit) {
            dst[i] = dst[i - 1] + limit;
        } else if (gap < -limit) {
            dst[i] = dst[i - 1] - limit;
        }
    }

    *dst_len = out;
    return (int)(checksum % 2147483629LL);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_filter_reduce(const int *src, int n, int stride, int pivot, int *dst, int *dst_len)
{
    if (src == 0 || dst == 0 || dst_len == 0 || n <= 0 || stride <= 0) {
        if (dst_len != 0) {
            *dst_len = 0;
        }
        return 0;
    }

    int limit = pivot >= 0 ? pivot : -pivot;
    int out = 0;
    long long checksum = 0;
    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)k * (ptrdiff_t)stride, byte_stride, vl);
        vint32m1_t vshifted = __riscv_vsub_vx_i32m1(vs, pivot, vl);
        vbool32_t mpos = __riscv_vmsge_vx_i32m1_b32(vshifted, 0, vl);
        size_t npos = __riscv_vcpop_m_b32(mpos, vl);
        if (npos) {
            vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(vshifted, mpos, vl);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t voff = __riscv_vadd_vx_u32m1(vid, (unsigned)k, vl);
            vuint32m1_t vind = __riscv_vmul_vx_u32m1(voff, (unsigned)stride, vl);
            vuint32m1_t vind_packed = __riscv_vcompress_vm_u32m1(vind, mpos, vl);

            size_t vl2 = __riscv_vsetvl_e32m1(npos);
            unsigned idx_buf[vl];
            __riscv_vse32_v_i32m1(dst + out, vpacked, vl2);
            __riscv_vse32_v_u32m1(idx_buf, vind_packed, vl2);

            for (size_t j = 0; j < npos; ++j) {
                int *slot = dst + out;
                if (out > 0 && *slot < dst[out - 1]) {
                    *slot = (dst[out - 1] + *slot) / 2;
                }
                int i = (int)idx_buf[j];
                checksum += (long long)(out + 1) * (*slot + i);
                out++;
            }
        }

        k += (int)vl;
    }

    for (int i = 1; i < out; ++i) {
        int gap = dst[i] - dst[i - 1];
        if (gap > limit) {
            dst[i] = dst[i - 1] + limit;
        } else if (gap < -limit) {
            dst[i] = dst[i - 1] - limit;
        }
    }

    *dst_len = out;
    return (int)(checksum % 2147483629LL);
}
