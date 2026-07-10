/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3767
 * Dataset record id: teacher::codenet_90cc76ee69a655cd_variant_a::grounded_direct_v1
 * sample_id: codenet_90cc76ee69a655cd_variant_a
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
int apply_strided_conditional_reduce(const int *src,
                                     const unsigned char *mask,
                                     int n,
                                     int stride,
                                     int preserve,
                                     int *accum,
                                     int accum_len,
                                     long long *reduced_sum)
{
    if (!src || !accum || !reduced_sum || n < 0 || stride <= 0 || accum_len <= 0) {
        return -1;
    }

    if (!preserve) {
        for (int i = 0; i < accum_len; ++i) {
            accum[i] = 0;
        }
    }

    long long sum = 0;
    int used = 0;

    for (int i = 0; i < n; ++i) {
        if (mask && mask[i] == 0) {
            continue;
        }

        int x = src[i * stride];
        int bucket = i % accum_len;
        int old = accum[bucket];

        if (x > old) {
            accum[bucket] = x;
        } else if (x < 0) {
            accum[bucket] = old + x;
            if (accum[bucket] < 0) {
                accum[bucket] = 0;
            }
        }

        sum += accum[bucket];
        ++used;
    }

    *reduced_sum = sum;
    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int apply_strided_conditional_reduce(const int *src,
                                     const unsigned char *mask,
                                     int n,
                                     int stride,
                                     int preserve,
                                     int *accum,
                                     int accum_len,
                                     long long *reduced_sum)
{
    if (!src || !accum || !reduced_sum || n < 0 || stride <= 0 || accum_len <= 0) {
        return -1;
    }

    if (!preserve) {
        int k = 0;
        while (k < accum_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(accum_len - k));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(accum + k, vz, vl);
            k += (int)vl;
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)accum_len);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vused = __riscv_vmv_v_x_i32m1(0, vlmax);

    int bucket_base = 0;
    int i = 0;
    while (i < n) {
        size_t chunk = (size_t)(n - i);
        if (chunk > (size_t)accum_len) {
            chunk = (size_t)accum_len;
        }
        size_t vl = __riscv_vsetvl_e32m1(chunk);

        int run1 = accum_len - bucket_base;
        if ((size_t)run1 > vl) {
            run1 = (int)vl;
        }
        int run2 = (int)vl - run1;

        const int *src_base = src + (ptrdiff_t)i * (ptrdiff_t)stride;

        if (run1 > 0) {
            size_t vl1 = (size_t)run1;
            vint32m1_t vx = __riscv_vlse32_v_i32m1(src_base, byte_stride, vl1);
            vint32m1_t vold = __riscv_vle32_v_i32m1(accum + bucket_base, vl1);

            vbool32_t m_active;
            if (mask) {
                vuint8mf4_t vmb = __riscv_vle8_v_u8mf4(mask + i, vl1);
                m_active = __riscv_vmsne_vx_u8mf4_b32(vmb, 0, vl1);
            }

            vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vx, vold, vl1);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl1);
            vbool32_t m_le = __riscv_vmsle_vv_i32m1_b32(vx, vold, vl1);
            vbool32_t m_neg_apply = __riscv_vmand_mm_b32(m_neg, m_le, vl1);

            if (mask) {
                m_gt = __riscv_vmand_mm_b32(m_gt, m_active, vl1);
                m_neg_apply = __riscv_vmand_mm_b32(m_neg_apply, m_active, vl1);
            }

            vint32m1_t vnew = vold;
            vint32m1_t vdiff_gt = __riscv_vsub_vv_i32m1(vx, vnew, vl1);
            vnew = __riscv_vadd_vv_i32m1_m(m_gt, vnew, vdiff_gt, vl1);

            vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vold, vx, vl1);
            vtmp = __riscv_vmax_vx_i32m1(vtmp, 0, vl1);
            vint32m1_t vdiff_neg = __riscv_vsub_vv_i32m1(vtmp, vnew, vl1);
            vnew = __riscv_vadd_vv_i32m1_m(m_neg_apply, vnew, vdiff_neg, vl1);

            __riscv_vse32_v_i32m1(accum + bucket_base, vnew, vl1);

            if (mask) {
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl1);
                vint32m1_t vcontrib = __riscv_vadd_vv_i32m1_m(m_active, vzero, vnew, vl1);
                vint64m2_t vcontrib64 = __riscv_vsext_vf2_i64m2(vcontrib, vl1);
                vsum = __riscv_vadd_vv_i64m2(vsum, vcontrib64, vl1);

                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl1);
                vint32m1_t vused_chunk = __riscv_vadd_vv_i32m1_m(m_active, vzero, vone, vl1);
                vused = __riscv_vadd_vv_i32m1(vused, vused_chunk, vl1);
            } else {
                vint64m2_t vnew64 = __riscv_vsext_vf2_i64m2(vnew, vl1);
                vsum = __riscv_vadd_vv_i64m2(vsum, vnew64, vl1);
            }
        }

        if (run2 > 0) {
            size_t vl2 = (size_t)run2;
            const int *src2 = src_base + (ptrdiff_t)run1 * (ptrdiff_t)stride;
            vint32m1_t vx = __riscv_vlse32_v_i32m1(src2, byte_stride, vl2);
            vint32m1_t vold = __riscv_vle32_v_i32m1(accum, vl2);

            vbool32_t m_active;
            if (mask) {
                vuint8mf4_t vmb = __riscv_vle8_v_u8mf4(mask + i + run1, vl2);
                m_active = __riscv_vmsne_vx_u8mf4_b32(vmb, 0, vl2);
            }

            vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vx, vold, vl2);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl2);
            vbool32_t m_le = __riscv_vmsle_vv_i32m1_b32(vx, vold, vl2);
            vbool32_t m_neg_apply = __riscv_vmand_mm_b32(m_neg, m_le, vl2);

            if (mask) {
                m_gt = __riscv_vmand_mm_b32(m_gt, m_active, vl2);
                m_neg_apply = __riscv_vmand_mm_b32(m_neg_apply, m_active, vl2);
            }

            vint32m1_t vnew = vold;
            vint32m1_t vdiff_gt = __riscv_vsub_vv_i32m1(vx, vnew, vl2);
            vnew = __riscv_vadd_vv_i32m1_m(m_gt, vnew, vdiff_gt, vl2);

            vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vold, vx, vl2);
            vtmp = __riscv_vmax_vx_i32m1(vtmp, 0, vl2);
            vint32m1_t vdiff_neg = __riscv_vsub_vv_i32m1(vtmp, vnew, vl2);
            vnew = __riscv_vadd_vv_i32m1_m(m_neg_apply, vnew, vdiff_neg, vl2);

            __riscv_vse32_v_i32m1(accum, vnew, vl2);

            if (mask) {
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl2);
                vint32m1_t vcontrib = __riscv_vadd_vv_i32m1_m(m_active, vzero, vnew, vl2);
                vint64m2_t vcontrib64 = __riscv_vsext_vf2_i64m2(vcontrib, vl2);
                vsum = __riscv_vadd_vv_i64m2(vsum, vcontrib64, vl2);

                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl2);
                vint32m1_t vused_chunk = __riscv_vadd_vv_i32m1_m(m_active, vzero, vone, vl2);
                vused = __riscv_vadd_vv_i32m1(vused, vused_chunk, vl2);
            } else {
                vint64m2_t vnew64 = __riscv_vsext_vf2_i64m2(vnew, vl2);
                vsum = __riscv_vadd_vv_i64m2(vsum, vnew64, vl2);
            }
        }

        i += (int)vl;
        bucket_base += (int)vl;
        if (bucket_base >= accum_len) {
            bucket_base -= accum_len;
        }
    }

    int used;
    if (mask) {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vused, vzero, vlmax);
        int used_buf[1];
        __riscv_vse32_v_i32m1(used_buf, vred, 1);
        used = used_buf[0];
    } else {
        used = n;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred64 = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
    int64_t sum_buf[1];
    __riscv_vse64_v_i64m1(sum_buf, vred64, 1);
    *reduced_sum = (long long)sum_buf[0];
    return used;
}
