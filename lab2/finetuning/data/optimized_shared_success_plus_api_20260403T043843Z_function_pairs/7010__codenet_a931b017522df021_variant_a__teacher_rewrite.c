/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7010
 * Dataset record id: teacher::codenet_a931b017522df021_variant_a::grounded_direct_v1
 * sample_id: codenet_a931b017522df021_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int codenet_variant_a_seed(const int *src, int n, int stride, int threshold, int *perm, int *out) {
    if (src == 0 || perm == 0 || out == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    int m = 0;
    for (int i = 0; i < n; i += stride) {
        perm[m++] = i;
    }

    unsigned int state = (unsigned int)n * 2654435761u ^ (unsigned int)(stride * 97 + threshold * 131);
    for (int i = m - 1; i > 0; --i) {
        state = state * 1664525u + 1013904223u;
        int p = (int)(state % (unsigned int)(i + 1));
        int t = perm[i];
        perm[i] = perm[p];
        perm[p] = t;
    }

    int acc = 0;
    int bias = 0;
    for (int k = 0; k < m; ++k) {
        const int *ptr = src + perm[k];
        int v = *ptr;
        if ((perm[k] & 1) == 0) {
            v += bias;
        } else {
            v -= bias;
        }

        if (v >= threshold) {
            acc += v;
            bias = (bias + (v & 3)) & 15;
        } else {
            acc -= threshold - v;
            bias = (bias + 1) & 15;
        }
        out[k] = v;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_variant_a_seed(const int *src, int n, int stride, int threshold, int *perm, int *out)
{
    if (src == 0 || perm == 0 || out == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    int m = 0;
    for (int i = 0; i < n; i += stride) {
        perm[m++] = i;
    }

    unsigned int state = (unsigned int)n * 2654435761u ^ (unsigned int)(stride * 97 + threshold * 131);
    for (int i = m - 1; i > 0; --i) {
        state = state * 1664525u + 1013904223u;
        int p = (int)(state % (unsigned int)(i + 1));
        int t = perm[i];
        perm[i] = perm[p];
        perm[p] = t;
    }

    int acc = 0;
    int bias = 0;

    for (int k = 0; k < m;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - k));
        const int32_t *perm32 = (const int32_t *)(perm + k);

        vint32m1_t vidx = __riscv_vle32_v_i32m1(perm32, vl);
        vuint32m1_t voff = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
        voff = __riscv_vsll_vx_u32m1(voff, 2, vl);
        vint32m1_t vvals = __riscv_vloxei32_v_i32m1((const int32_t *)src, voff, vl);

        for (size_t lane = 0; lane < vl; ++lane) {
            int idx = __riscv_vmv_x_s_i32m1_i32(vidx);
            int v = __riscv_vmv_x_s_i32m1_i32(vvals);

            if ((idx & 1) == 0) {
                v += bias;
            } else {
                v -= bias;
            }

            if (v >= threshold) {
                acc += v;
                bias = (bias + (v & 3)) & 15;
            } else {
                acc -= threshold - v;
                bias = (bias + 1) & 15;
            }

            out[k + (int)lane] = v;

            vidx = __riscv_vslidedown_vx_i32m1(vidx, 1, vl);
            vvals = __riscv_vslidedown_vx_i32m1(vvals, 1, vl);
        }

        k += (int)vl;
    }

    return acc;
}
