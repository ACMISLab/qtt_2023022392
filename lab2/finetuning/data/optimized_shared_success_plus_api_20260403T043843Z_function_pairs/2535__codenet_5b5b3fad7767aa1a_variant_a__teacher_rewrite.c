/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2535
 * Dataset record id: teacher::codenet_5b5b3fad7767aa1a_variant_a::grounded_direct_v1
 * sample_id: codenet_5b5b3fad7767aa1a_variant_a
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
int pack_and_score_membership(const int *src, int n, const int *keys, int key_count, int stride, int *packed)
{
    int write_idx = 0;
    int score = 0;

    if (stride < 1) {
        stride = 1;
    }

    for (int i = 0; i < n; i += stride) {
        const int *p = src + i;
        int v = p[0];
        int hit = 0;

        for (int k = 0; k < key_count; ++k) {
            if (v == keys[k]) {
                hit = 1;
                break;
            }
        }

        if (hit) {
            packed[write_idx++] = v;
            score += v;
        } else if (((i / stride) & 1) == 0) {
            score -= v;
        } else {
            score += v / 2;
        }
    }

    return score + write_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pack_and_score_membership(const int *src, int n, const int *keys, int key_count, int stride, int *packed)
{
    int write_idx = 0;
    int score = 0;

    if (stride < 1) {
        stride = 1;
    }

    int t = 0;
    for (int i = 0; i < n; i += stride, ++t) {
        int v = src[i];
        int hit = 0;

        const int *kptr = keys;
        int remaining = key_count;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vkeys = __riscv_vle32_v_i32m1((const int32_t *)kptr, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vkeys, v, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                hit = 1;
                break;
            }
            kptr += (int)vl;
            remaining -= (int)vl;
        }

        if (hit) {
            packed[write_idx++] = v;
            score += v;
        } else if ((t & 1) == 0) {
            score -= v;
        } else {
            score += v / 2;
        }
    }

    return score + write_idx;
}
