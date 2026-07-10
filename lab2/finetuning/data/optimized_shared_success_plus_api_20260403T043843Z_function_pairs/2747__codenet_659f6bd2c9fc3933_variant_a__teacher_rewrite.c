/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2747
 * Dataset record id: teacher::codenet_659f6bd2c9fc3933_variant_a::grounded_direct_v1
 * sample_id: codenet_659f6bd2c9fc3933_variant_a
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
int compact_strided_levels(const int *src, int n, int stride, int *levels, int level_cap, long *score) {
    int top = 0;
    long acc = 0;

    if (src == 0 || levels == 0 || n <= 0 || stride <= 0 || level_cap <= 0) {
        if (score != 0) {
            *score = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = src[i * stride];

        if (v < 0) {
            v = -(v / 2);
        }
        if (v == 0) {
            continue;
        }

        while (top > 0 && v <= levels[top - 1]) {
            v += levels[top - 1] / 4;
            --top;
        }

        if (top < level_cap) {
            levels[top] = v;
            ++top;
        } else {
            int j = 1;
            while (j < level_cap) {
                levels[j - 1] = levels[j];
                ++j;
            }
            levels[level_cap - 1] = v;
        }
    }

    for (int i = 0; i < top; ++i) {
        if ((i & 1) == 0) {
            acc += (long)levels[i] * (i + 1);
        } else {
            acc -= (long)levels[i];
        }
    }

    if (score != 0) {
        *score = acc;
    }
    return top;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_strided_levels(const int *src, int n, int stride, int *levels, int level_cap, long *score)
{
    int top = 0;
    long acc = 0;

    if (src == 0 || levels == 0 || n <= 0 || stride <= 0 || level_cap <= 0) {
        if (score != 0) {
            *score = 0;
        }
        return 0;
    }

    const int *p = src;
    for (int i = 0; i < n; ++i, p += stride) {
        int v = *p;

        if (v < 0) {
            v = -(v / 2);
        }
        if (v == 0) {
            continue;
        }

        while (top > 0 && v <= levels[top - 1]) {
            v += levels[top - 1] / 4;
            --top;
        }

        if (top < level_cap) {
            levels[top] = v;
            ++top;
        } else {
            for (int j = 1; j < level_cap; ++j) {
                levels[j - 1] = levels[j];
            }
            levels[level_cap - 1] = v;
        }
    }

    if (top > 0) {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint64m2_t veven = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint64m2_t vodd = __riscv_vmv_v_x_i64m2(0, vlmax);

        int i = 0;
        while (i < top) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(top - i));
            vint32m1_t vlev = __riscv_vle32_v_i32m1((const int32_t *)(levels + i), vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (unsigned)i, vl);
            vuint32m1_t parity = __riscv_vand_vx_u32m1(idx, 1u, vl);
            vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(parity, 0u, vl);
            vbool32_t m_odd = __riscv_vmseq_vx_u32m1_b32(parity, 1u, vl);

            vuint32m1_t mul_u = __riscv_vadd_vx_u32m1(idx, 1u, vl);
            vint32m1_t mul = __riscv_vreinterpret_v_u32m1_i32m1(mul_u);

            veven = __riscv_vwmacc_vv_i64m2_m(m_even, veven, vlev, mul, vl);
            vodd = __riscv_vwmacc_vx_i64m2_m(m_odd, vodd, 1, vlev, vl);

            i += (int)vl;
        }

        size_t vlred = __riscv_vsetvl_e64m2(vlmax);
        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, vlred);

        vint64m1_t r_even = __riscv_vredsum_vs_i64m2_i64m1(veven, vinit, vlred);
        vint64m1_t r_odd = __riscv_vredsum_vs_i64m2_i64m1(vodd, vinit, vlred);

        long sum_even = (long)__riscv_vmv_x_s_i64m1_i64(r_even);
        long sum_odd = (long)__riscv_vmv_x_s_i64m1_i64(r_odd);
        acc = sum_even - sum_odd;
    }

    if (score != 0) {
        *score = acc;
    }
    return top;
}
