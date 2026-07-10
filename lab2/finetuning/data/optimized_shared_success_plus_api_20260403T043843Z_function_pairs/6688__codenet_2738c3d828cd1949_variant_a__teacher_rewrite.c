/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6688
 * Dataset record id: teacher::codenet_2738c3d828cd1949_variant_a::grounded_direct_v1
 * sample_id: codenet_2738c3d828cd1949_variant_a
 * split: val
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
long long compute_strided_lift_scores(
    int n,
    int maxlift,
    const int *parent,
    const int *visit_order,
    int *depth,
    int *jump_table,
    const int *samples,
    int sample_stride,
    int *scores)
{
    long long total = 0;
    for (int idx = 0; idx < n; ++idx) {
        int u = visit_order[idx];
        int p = parent[u];

        depth[u] = (p >= 0) ? (depth[p] + 1) : 0;

        int row = u * maxlift;
        jump_table[row] = p;
        for (int k = 1; k < maxlift; ++k) {
            int prev = jump_table[row + k - 1];
            if (prev >= 0) {
                jump_table[row + k] = jump_table[prev * maxlift + (k - 1)];
            } else {
                jump_table[row + k] = -1;
            }
        }

        int acc = 0;
        int base = u * sample_stride;
        for (int s = 0; s < sample_stride; ++s) {
            int v = samples[base + s];
            if ((s & 1) == 0) {
                acc += v;
            } else if (v > acc) {
                acc = v;
            } else {
                acc -= (acc - v) / 3;
            }
        }

        int step = 1;
        int anc = u;
        while (step < maxlift && anc >= 0) {
            int next = jump_table[anc * maxlift + step];
            if (next >= 0) {
                acc += depth[next];
            } else {
                acc -= step;
            }
            anc = next;
            step <<= 1;
        }

        if (p >= 0 && acc < scores[p]) {
            acc = (acc + scores[p]) / 2;
        }

        scores[u] = acc;
        total += (long long)acc;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long compute_strided_lift_scores(int n, int maxlift, const int *parent, const int *visit_order, int *depth, int *jump_table, const int *samples, int sample_stride, int *scores)
{
    long long total = 0;

    for (int idx = 0; idx < n; ++idx) {
        int u = visit_order[idx];
        int p = parent[u];

        depth[u] = (p >= 0) ? (depth[p] + 1) : 0;

        int row = u * maxlift;
        jump_table[row] = p;
        int k = 1;
        for (; k < maxlift; ++k) {
            int prev = jump_table[row + k - 1];
            if (prev < 0) {
                break;
            }
            jump_table[row + k] = jump_table[prev * maxlift + (k - 1)];
        }
        if (k < maxlift) {
            int rem = maxlift - k;
            int32_t *dst = (int32_t *)jump_table + row + k;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
                __riscv_vse32_v_i32m1(dst, vneg1, vl);
                dst += vl;
                rem -= (int)vl;
            }
        }

        int acc = 0;
        int base = u * sample_stride;
        const int *sp = samples + base;
        int s = 0;

        for (; s + 1 < sample_stride; s += 2) {
            acc += sp[s];
            int v = sp[s + 1];
            if (v > acc) {
                acc = v;
            } else {
                acc -= (acc - v) / 3;
            }
        }

        if (s < sample_stride) {
            int v = sp[s];
            if ((s & 1) == 0) {
                acc += v;
            } else if (v > acc) {
                acc = v;
            } else {
                acc -= (acc - v) / 3;
            }
        }

        int step = 1;
        int anc = u;
        while (step < maxlift && anc >= 0) {
            int next = jump_table[anc * maxlift + step];
            if (next >= 0) {
                acc += depth[next];
            } else {
                acc -= step;
            }
            anc = next;
            step <<= 1;
        }

        if (p >= 0 && acc < scores[p]) {
            acc = (acc + scores[p]) / 2;
        }

        scores[u] = acc;
        total += (long long)acc;
    }

    return total;
}
