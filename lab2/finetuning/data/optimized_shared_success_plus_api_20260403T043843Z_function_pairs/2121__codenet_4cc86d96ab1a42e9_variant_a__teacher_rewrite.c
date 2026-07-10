/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2121
 * Dataset record id: teacher::codenet_4cc86d96ab1a42e9_variant_a::grounded_direct_v1
 * sample_id: codenet_4cc86d96ab1a42e9_variant_a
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
int compress_strided_segments(const int *input, int *output, int n, int stride, int threshold)
{
    if (input == 0 || output == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int out_len = 0;
    int segment_sum = 0;
    int segment_count = 0;

    for (int i = 0; i < n; ++i) {
        int x = input[i * stride];
        if (x >= threshold) {
            segment_sum += x;
            ++segment_count;
        } else if (segment_count > 0) {
            output[out_len++] = segment_sum / segment_count;
            segment_sum = 0;
            segment_count = 0;
        }
    }

    if (segment_count > 0) {
        output[out_len++] = segment_sum / segment_count;
    }

    int passes = 0;
    while (passes < out_len) {
        int stable = 1;
        for (int i = 1; i < out_len; ++i) {
            if (output[i] < output[i - 1]) {
                int d = output[i - 1] - output[i];
                output[i] += d / 2 + (d & 1);
                stable = 0;
            }
        }
        if (stable) {
            break;
        }
        ++passes;
    }

    int checksum = 0;
    for (int i = 0; i < out_len; ++i) {
        checksum += output[i] * (i + 1);
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compress_strided_segments(const int *input, int *output, int n, int stride, int threshold)
{
    if (input == 0 || output == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int out_len = 0;
    int segment_sum = 0;
    int segment_count = 0;

    for (int i = 0; i < n; ++i) {
        int x = input[i * stride];
        if (x >= threshold) {
            segment_sum += x;
            ++segment_count;
        } else if (segment_count > 0) {
            output[out_len++] = segment_sum / segment_count;
            segment_sum = 0;
            segment_count = 0;
        }
    }

    if (segment_count > 0) {
        output[out_len++] = segment_sum / segment_count;
    }

    int passes = 0;
    while (passes < out_len) {
        int stable = 1;
        for (int i = 1; i < out_len; ++i) {
            if (output[i] < output[i - 1]) {
                int d = output[i - 1] - output[i];
                output[i] += d / 2 + (d & 1);
                stable = 0;
            }
        }
        if (stable) {
            break;
        }
        ++passes;
    }

    int checksum = 0;
    if (out_len > 0) {
        const size_t nout = (size_t)out_len;
        const size_t vlmax = __riscv_vsetvl_e32m1(nout);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        for (size_t i = 0; i < nout; i += vlmax) {
            const size_t rem = nout - i;
            const vbool32_t m =
                __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            const vint32m1_t vout = __riscv_vle32_v_i32m1_m(m, output + i, vlmax);
            const vuint32m1_t vfac_u =
                __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1u), vlmax);
            const vint32m1_t vfac = __riscv_vreinterpret_v_u32m1_i32m1(vfac_u);
            vacc = __riscv_vwmacc_vv_i64m2_m(m, vacc, vout, vfac, vlmax);
        }

        __riscv_vsetvl_e64m2(vlmax);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        checksum = (int)__riscv_vmv_x_s_i64m1_i64(vsum);
    }

    return checksum;
}
