/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5366
 * Dataset record id: teacher::codenet_d597c8d1562ad262_variant_a::grounded_direct_v1
 * sample_id: codenet_d597c8d1562ad262_variant_a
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
long long reduce_upper_with_stride(const int *adj, int n, int ld, int inf_value, int stride, int *row_metric) {
    if (!adj || !row_metric || n <= 0 || ld <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    long long total = 0;
    for (int i = 0; i < n; ++i) {
        int hits = 0;
        int acc = 0;
        const int *row = adj + i * ld;

        for (int j = i + 1; j < n; j += stride) {
            int w = row[j];
            if (w >= 0 && w < inf_value) {
                total += (long long)w;
                acc += w;
                hits++;
                if ((w & 1) == 0) {
                    acc += 1;
                }
            } else if ((j - i) > stride) {
                acc -= 1;
            }
        }

        if (hits > 0) {
            row_metric[i] = acc / hits;
        } else {
            row_metric[i] = -1;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_upper_with_stride(const int *adj, int n, int ld, int inf_value, int stride, int *row_metric)
{
    if (!adj || !row_metric || n <= 0 || ld <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    long long total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ++i) {
        int hits = 0;
        int acc = 0;
        const int *row = adj + (ptrdiff_t)i * (ptrdiff_t)ld;
        int j = i + 1;

        if (j < n) {
            int w = row[j];
            if (w >= 0 && w < inf_value) {
                total += (long long)w;
                acc += w;
                hits += 1;
                if ((w & 1) == 0) {
                    acc += 1;
                }
            }
            j += stride;
        }

        if (j < n) {
            int remaining_total = (n - 1 - j) / stride + 1;

            size_t vlacc = __riscv_vsetvl_e64m2((size_t)remaining_total);
            vint64m2_t vsum_w = __riscv_vmv_v_x_i64m2(0, vlacc);
            vint64m2_t vhits = __riscv_vmv_v_x_i64m2(0, vlacc);
            vint64m2_t veven = __riscv_vmv_v_x_i64m2(0, vlacc);
            vint64m2_t vinvalid = __riscv_vmv_v_x_i64m2(0, vlacc);

            while (j < n) {
                int remaining = (n - 1 - j) / stride + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t vw = __riscv_vlse32_v_i32m1((const int32_t *)(row + j), byte_stride, vl);

                vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vw, 0, vl);
                vbool32_t m_ltinf = __riscv_vmslt_vx_i32m1_b32(vw, inf_value, vl);
                vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge0, m_ltinf, vl);
                vbool32_t m_invalid = __riscv_vmnot_m_b32(m_valid, vl);

                vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);

                vint32m1_t v_w_valid = __riscv_vmerge_vxm_i32m1(vw, 0, m_invalid, vl);
                vint64m2_t v_w_valid64 = __riscv_vsext_vf2_i64m2(v_w_valid, vl);
                vsum_w = __riscv_vadd_vv_i64m2(vsum_w, v_w_valid64, vl);

                vint32m1_t vhit32 = __riscv_vmerge_vxm_i32m1(vzero32, 1, m_valid, vl);
                vint32m1_t vinvalid32 = __riscv_vmerge_vxm_i32m1(vzero32, 1, m_invalid, vl);

                vint32m1_t v_and1 = __riscv_vand_vx_i32m1(vw, 1, vl);
                vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(v_and1, 0, vl);
                vbool32_t m_even_valid = __riscv_vmand_mm_b32(m_even, m_valid, vl);
                vint32m1_t veven32 = __riscv_vmerge_vxm_i32m1(vzero32, 1, m_even_valid, vl);

                vint64m2_t vhit64 = __riscv_vsext_vf2_i64m2(vhit32, vl);
                vint64m2_t vinvalid64 = __riscv_vsext_vf2_i64m2(vinvalid32, vl);
                vint64m2_t veven64 = __riscv_vsext_vf2_i64m2(veven32, vl);

                vhits = __riscv_vadd_vv_i64m2(vhits, vhit64, vl);
                vinvalid = __riscv_vadd_vv_i64m2(vinvalid, vinvalid64, vl);
                veven = __riscv_vadd_vv_i64m2(veven, veven64, vl);

                j += (int)vl * stride;
            }

            vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);

            vint64m1_t vred_w = __riscv_vredsum_vs_i64m2_i64m1(vsum_w, vzero64, vlacc);
            vint64m1_t vred_hits = __riscv_vredsum_vs_i64m2_i64m1(vhits, vzero64, vlacc);
            vint64m1_t vred_even = __riscv_vredsum_vs_i64m2_i64m1(veven, vzero64, vlacc);
            vint64m1_t vred_invalid = __riscv_vredsum_vs_i64m2_i64m1(vinvalid, vzero64, vlacc);

            long sum_w = 0;
            long sum_hits = 0;
            long sum_even = 0;
            long sum_invalid = 0;

            __riscv_vse64_v_i64m1(&sum_w, vred_w, 1);
            __riscv_vse64_v_i64m1(&sum_hits, vred_hits, 1);
            __riscv_vse64_v_i64m1(&sum_even, vred_even, 1);
            __riscv_vse64_v_i64m1(&sum_invalid, vred_invalid, 1);

            total += (long long)sum_w;
            acc += (int)sum_w;
            acc += (int)sum_even;
            acc -= (int)sum_invalid;
            hits += (int)sum_hits;
        }

        if (hits > 0) {
            row_metric[i] = acc / hits;
        } else {
            row_metric[i] = -1;
        }
    }

    return total;
}
