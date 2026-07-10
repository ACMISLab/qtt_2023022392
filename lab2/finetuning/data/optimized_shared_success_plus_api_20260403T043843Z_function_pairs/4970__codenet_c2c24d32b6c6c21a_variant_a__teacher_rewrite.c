/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4970
 * Dataset record id: teacher::codenet_c2c24d32b6c6c21a_variant_a::grounded_direct_v1
 * sample_id: codenet_c2c24d32b6c6c21a_variant_a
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
int stride_filter_reduce(const int *src, int n, int stride, int threshold, int *dst, int dst_cap, int *sum_out)
{
    int i = 0;
    int written = 0;
    int sum = 0;

    if (!src || !dst || n <= 0 || stride <= 0 || dst_cap <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    while (i < n && written < dst_cap) {
        int v = src[i * stride];

        if (v >= threshold) {
            dst[written] = v - threshold;
            sum += dst[written];
            written++;
        } else if (v > 0) {
            sum += v;
        }

        i++;
    }

    if (sum_out) {
        *sum_out = sum;
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_filter_reduce(const int *src, int n, int stride, int threshold, int *dst, int dst_cap, int *sum_out)
{
    if (!src || !dst || n <= 0 || stride <= 0 || dst_cap <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    int i = 0;
    int written = 0;
    int sum_scalar = 0;

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < n && written < dst_cap) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *base = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, threshold, vl);
        size_t k = (size_t)__riscv_vcpop_m_b32(m_ge, vl);

        int cap_rem = dst_cap - written;
        if (k >= (size_t)cap_rem) {
            break;
        }

        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(v, threshold, vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vzero, v, m_pos, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vpos, vdiff, m_ge, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);

        if (k) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(vdiff, m_ge, vl);
            size_t vlk = __riscv_vsetvl_e32m1(k);
            __riscv_vse32_v_i32m1((int32_t *)(dst + written), packed, vlk);
            written += (int)k;
        }

        i += (int)vl;
    }

    while (i < n && written < dst_cap) {
        int v = src[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (v >= threshold) {
            int outv = v - threshold;
            dst[written] = outv;
            sum_scalar += outv;
            written++;
        } else if (v > 0) {
            sum_scalar += v;
        }
        i++;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax)) + sum_scalar;

    if (sum_out) {
        *sum_out = sum;
    }

    return written;
}
