/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6527
 * Dataset record id: teacher::codenet_1d2d6f285ce3bd2d_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1d2d6f285ce3bd2d_variant_a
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
long long prime_stride_conditional_reduce(const int *arr, int n, int stride, unsigned char *mask, int *prime_count)
{
    if (arr == 0 || mask == 0 || n <= 0 || stride <= 0) {
        if (prime_count != 0) {
            *prime_count = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1u;
    }
    if (n > 0) {
        mask[0] = 0u;
    }
    if (n > 1) {
        mask[1] = 0u;
    }

    for (int i = 2; i * i < n; ++i) {
        if (mask[i] == 0u) {
            continue;
        }
        for (int j = i * i; j < n; j += i) {
            mask[j] = 0u;
        }
    }

    long long total = 0;
    int count = 0;
    for (int i = 2; i < n; ++i) {
        long long v = (long long)*(arr + i * stride);
        if (mask[i] != 0u) {
            total += (v >= 0) ? v : ((-v) >> 1);
            ++count;
        } else if (((i & 1) == 0) && v < 0) {
            total += -v;
        }
    }

    if (prime_count != 0) {
        *prime_count = count;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long prime_stride_conditional_reduce(const int *arr, int n, int stride, unsigned char *mask, int *prime_count)
{
    if (arr == 0 || mask == 0 || n <= 0 || stride <= 0) {
        if (prime_count != 0) {
            *prime_count = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1u;
    }
    if (n > 0) {
        mask[0] = 0u;
    }
    if (n > 1) {
        mask[1] = 0u;
    }

    for (int i = 2; i * i < n; ++i) {
        if (mask[i] == 0u) {
            continue;
        }
        for (int j = i * i; j < n; j += i) {
            mask[j] = 0u;
        }
    }

    long long total = 0;
    int count = 0;
    if (n > 2) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int i = 2;

        size_t vlmax = __riscv_vsetvl_e32m4((size_t)(n - i));
        vuint32m4_t vcount = __riscv_vmv_v_x_u32m4(0, vlmax);
        vint64m8_t vsum = __riscv_vmv_v_x_i64m8(0, vlmax);

        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));

            vint32m4_t v = __riscv_vlse32_v_i32m4(arr + (ptrdiff_t)i * stride, byte_stride, vl);
            vuint8m1_t vmask = __riscv_vle8_v_u8m1(mask + i, vl);
            vbool8_t m_prime = __riscv_vmsne_vx_u8m1_b8(vmask, 0, vl);

            vint64m8_t v64 = __riscv_vwadd_vx_i64m8(v, 0, vl);
            vbool8_t m_neg = __riscv_vmslt_vx_i64m8_b8(v64, 0, vl);
            vint64m8_t v_neg64 = __riscv_vneg_v_i64m8(v64, vl);
            vint64m8_t v_half64 = __riscv_vsra_vx_i64m8(v_neg64, 1, vl);
            vint64m8_t v_term64 = __riscv_vmerge_vvm_i64m8(v64, v_half64, m_neg, vl);

            vint64m8_t v_zero64_local = __riscv_vmv_v_x_i64m8(0, vl);
            vint64m8_t v_prime64 = __riscv_vmerge_vvm_i64m8(v_zero64_local, v_term64, m_prime, vl);
            vsum = __riscv_vadd_vv_i64m8(vsum, v_prime64, vl);

            vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
            vuint32m4_t vidx = __riscv_vadd_vx_u32m4(vid, (uint32_t)i, vl);
            vuint32m4_t vidx_and1 = __riscv_vand_vx_u32m4(vidx, 1u, vl);
            vbool8_t m_even = __riscv_vmseq_vx_u32m4_b8(vidx_and1, 0u, vl);

            vbool8_t m_nonprime = __riscv_vmnot_m_b8(m_prime, vl);
            vbool8_t m_np_even = __riscv_vmand_mm_b8(m_nonprime, m_even, vl);
            vbool8_t m_add2 = __riscv_vmand_mm_b8(m_np_even, m_neg, vl);

            vint64m8_t v_np64 = __riscv_vmerge_vvm_i64m8(v_zero64_local, v_neg64, m_add2, vl);
            vsum = __riscv_vadd_vv_i64m8(vsum, v_np64, vl);

            vuint32m4_t v_zero_u32 = __riscv_vmv_v_x_u32m4(0, vl);
            vuint32m4_t v_one_u32 = __riscv_vmv_v_x_u32m4(1, vl);
            vuint32m4_t v_inc = __riscv_vmerge_vvm_u32m4(v_zero_u32, v_one_u32, m_prime, vl);
            vcount = __riscv_vadd_vv_u32m4(vcount, v_inc, vl);

            i += (int)vl;
        }

        vint64m1_t v_zero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t v_red = __riscv_vredsum_vs_i64m8_i64m1(vsum, v_zero64, vlmax);
        int64_t red_buf[1];
        __riscv_vse64_v_i64m1(red_buf, v_red, 1);
        total = (long long)red_buf[0];

        vuint32m1_t v_zero32m1 = __riscv_vmv_v_x_u32m1(0, vlmax);
        vuint32m1_t v_redc = __riscv_vredsum_vs_u32m4_u32m1(vcount, v_zero32m1, vlmax);
        uint32_t count_buf[1];
        __riscv_vse32_v_u32m1(count_buf, v_redc, 1);
        count = (int)count_buf[0];
    }

    if (prime_count != 0) {
        *prime_count = count;
    }
    return total;
}
