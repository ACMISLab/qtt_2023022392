/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2663
 * Dataset record id: teacher::codenet_61dd79bc09baba69_variant_a::grounded_direct_v1
 * sample_id: codenet_61dd79bc09baba69_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int append_filtered_stride_reduce(int *dst, int dst_len, int empty_marker,
                                  const int *src, int src_len, int stride,
                                  int threshold, int *reduced_sum) {
    if (dst == 0 || src == 0 || reduced_sum == 0 || dst_len <= 0 || src_len <= 0 || stride <= 0) {
        return -1;
    }

    int tail = 0;
    while (tail < dst_len && *(dst + tail) != empty_marker) {
        tail++;
    }

    if (tail >= dst_len) {
        *reduced_sum = 0;
        return 0;
    }

    int kept = 0;
    int sum = 0;
    int pos = 0;
    while (pos < src_len && tail < dst_len) {
        int v = *(src + pos);
        if (v > threshold) {
            int adjusted = v - threshold;
            *(dst + tail) = adjusted;
            tail++;
            kept++;
            sum += adjusted;
        }
        pos += stride;
    }

    if (tail < dst_len) {
        *(dst + tail) = empty_marker;
    }

    *reduced_sum = sum;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int append_filtered_stride_reduce(int *dst, int dst_len, int empty_marker, const int *src, int src_len, int stride, int threshold, int *reduced_sum)
{
    if (dst == 0 || src == 0 || reduced_sum == 0 || dst_len <= 0 || src_len <= 0 || stride <= 0) {
        return -1;
    }

    int tail = 0;
    while (tail < dst_len && dst[tail] != empty_marker) {
        tail++;
    }

    if (tail >= dst_len) {
        *reduced_sum = 0;
        return 0;
    }

    int kept = 0;
    int sum_scalar = 0;

    const int count = (src_len + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    while (i < (size_t)count && tail < dst_len) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)count - i);
        const int *base = src + (ptrdiff_t)i * (ptrdiff_t)stride;

        const vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        const vbool32_t vgt = __riscv_vmsgt_vx_i32m1_b32(vs, threshold, vl);
        const size_t n_kept = __riscv_vcpop_m_b32(vgt, vl);

        if (n_kept != 0) {
            if ((size_t)tail + n_kept > (size_t)dst_len) {
                break;
            }

            const vint32m1_t vadj = __riscv_vsub_vx_i32m1(vs, threshold, vl);
            const vint32m1_t vadj_masked = __riscv_vmerge_vxm_i32m1(vadj, 0, vgt, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vadj_masked, vl);

            const vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(vadj, vgt, vl);
            __riscv_vse32_v_i32m1(dst + tail, vpacked, n_kept);

            tail += (int)n_kept;
            kept += (int)n_kept;
        }

        i += vl;
    }

    if (i < (size_t)count && tail < dst_len) {
        int pos = (int)((ptrdiff_t)i * (ptrdiff_t)stride);
        while (pos < src_len && tail < dst_len) {
            const int v = src[pos];
            if (v > threshold) {
                const int adjusted = v - threshold;
                dst[tail] = adjusted;
                tail++;
                kept++;
                sum_scalar += adjusted;
            }
            pos += stride;
        }
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    const int sum_vec = __riscv_vmv_x_s_i32m1_i32(vred);

    if (tail < dst_len) {
        dst[tail] = empty_marker;
    }

    *reduced_sum = sum_vec + sum_scalar;
    return kept;
}
