/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6746
 * Dataset record id: teacher::codenet_3b059c961f8211bf_variant_a::grounded_direct_v1
 * sample_id: codenet_3b059c961f8211bf_variant_a
 * split: val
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
int trie_stride_match_reduce(
    const unsigned char *s,
    int n,
    const int *splitchar,
    const int *lokid,
    const int *eqkid,
    const int *hikid,
    const int *node_weight,
    int root,
    int stride,
    int *score_out)
{
    int p = root;
    int pos = 0;
    int score = 0;
    int matched = 0;

    if (stride <= 0) {
        stride = 1;
    }

    while (p >= 0 && pos < n) {
        int sc = (int)*(s + pos);
        int d = sc - splitchar[p];
        int w = node_weight[p];

        if (d == 0) {
            score += w;
            if (sc == 0) {
                matched = 1;
                break;
            }
            pos += stride;
            p = eqkid[p];
        } else if (d < 0) {
            score -= w;
            p = lokid[p];
        } else {
            score += (w >> 1);
            p = hikid[p];
        }
    }

    while (pos < n) {
        int v = (int)*(s + pos);
        if ((v & 1) == 0) {
            score += v;
        } else {
            score -= v;
        }
        pos += stride;
    }

    if (score_out != 0) {
        *score_out = score;
    }

    return matched;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int trie_stride_match_reduce(const unsigned char *s, int n, const int *splitchar, const int *lokid, const int *eqkid, const int *hikid, const int *node_weight, int root, int stride, int *score_out)
{
    int p = root;
    int pos = 0;
    int score = 0;
    int matched = 0;

    if (stride <= 0) {
        stride = 1;
    }

    while (p >= 0 && pos < n) {
        int sc = (int)*(s + pos);
        int d = sc - splitchar[p];
        int w = node_weight[p];

        if (d == 0) {
            score += w;
            if (sc == 0) {
                matched = 1;
                break;
            }
            pos += stride;
            p = eqkid[p];
        } else if (d < 0) {
            score -= w;
            p = lokid[p];
        } else {
            score += (w >> 1);
            p = hikid[p];
        }
    }

    if (pos < n) {
        int count = (n - pos + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e32m4((size_t)count);
        vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vl);

        int k = 0;
        const unsigned char *sp = s + pos;
        for (; k + (int)vl <= count; k += (int)vl) {
            size_t vl8 = __riscv_vsetvl_e8m1(vl);
            vuint8m1_t v8 = __riscv_vlse8_v_u8m1(sp + (long)k * (long)stride, (long)stride, vl8);
            vuint8m1_t vbit = __riscv_vand_vx_u8m1(v8, 1, vl8);
            vbool8_t odd = __riscv_vmsne_vx_u8m1_b8(vbit, 0, vl8);

            size_t vl16 = __riscv_vsetvl_e16m2(vl8);
            vuint16m2_t v16 = __riscv_vwaddu_vx_u16m2(v8, 0, vl16);

            size_t vl32 = __riscv_vsetvl_e32m4(vl16);
            vuint32m4_t v32u = __riscv_vwaddu_vx_u32m4(v16, 0, vl32);
            vint32m4_t v32 = __riscv_vreinterpret_v_u32m4_i32m4(v32u);
            vint32m4_t vneg = __riscv_vneg_v_i32m4(v32, vl32);
            vint32m4_t vterm = __riscv_vmerge_vvm_i32m4(v32, vneg, odd, vl32);
            vacc = __riscv_vadd_vv_i32m4(vacc, vterm, vl32);
        }

        size_t vlred = __riscv_vsetvl_e32m4(vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlred);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vred, 1);
        score += (int)tmp;

        pos += k * stride;
        while (pos < n) {
            int v = (int)*(s + pos);
            if ((v & 1) == 0) {
                score += v;
            } else {
                score -= v;
            }
            pos += stride;
        }
    }

    if (score_out != 0) {
        *score_out = score;
    }

    return matched;
}
