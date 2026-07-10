/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2364
 * Dataset record id: teacher::codenet_55e82f9f1cb5c4f6_variant_a::grounded_direct_v1
 * sample_id: codenet_55e82f9f1cb5c4f6_variant_a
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
long long fuse_stride_filter(const int *input, int *selected, int n, int stride, int threshold) {
    int m = 0;
    long long score = 0;
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = input[i * stride];

        if (v >= threshold) {
            int p = m;
            while (p > 0 && selected[p - 1] > v) {
                selected[p] = selected[p - 1];
                --p;
            }
            selected[p] = v;
            ++m;
        } else if (m > 0 && selected[m - 1] > threshold) {
            selected[m - 1] -= 1;
        }
    }

    for (int i = 0; i < m; ++i) {
        score += (long long)(i + 1) * (long long)selected[i];
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long fuse_stride_filter(const int *input, int *selected, int n, int stride, int threshold)
{
    int m = 0;

    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = input[i * stride];

        if (v >= threshold) {
            int p = m;
            while (p > 0 && selected[p - 1] > v) {
                selected[p] = selected[p - 1];
                --p;
            }
            selected[p] = v;
            ++m;
        } else if (m > 0 && selected[m - 1] > threshold) {
            selected[m - 1] -= 1;
        }
    }

    if (m <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < m;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));

        vint32m1_t vsel = __riscv_vle32_v_i32m1(selected + i, vl);
        vint64m2_t vsel64 = __riscv_vwadd_vx_i64m2(vsel, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
        vint32m1_t vidx_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vidx);
        vint64m2_t vidx64 = __riscv_vwadd_vx_i64m2(vidx_i32, 0, vl);

        vint64m2_t vprod = __riscv_vmul_vv_i64m2(vsel64, vidx64, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);

        i += (int)vl;
    }

    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, (size_t)1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t partial = 0;
    __riscv_vse64_v_i64m1(&partial, vred, (size_t)1);
    return (long long)partial;
}
