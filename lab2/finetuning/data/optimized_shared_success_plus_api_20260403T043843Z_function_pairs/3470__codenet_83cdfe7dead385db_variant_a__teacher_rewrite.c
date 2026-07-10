/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3470
 * Dataset record id: teacher::codenet_83cdfe7dead385db_variant_a::grounded_direct_v1
 * sample_id: codenet_83cdfe7dead385db_variant_a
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
int score_strided_series(const int *series, int count, int stride, int jump_penalty)
{
    int score = 0;
    if (series == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    int last = (count - 1) * stride;
    for (int idx = 0; idx <= last; idx += stride) {
        int current = series[idx];
        if (idx + stride <= last) {
            int next = series[idx + stride];
            if (current < next && (next - current) >= jump_penalty) {
                score -= current;
                continue;
            }
        }

        if (current >= 0) {
            score += current;
        } else {
            score += current / 2;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_series(const int *series, int count, int stride, int jump_penalty)
{
    if (series == 0 || count <= 0 || stride <= 0) {
        return 0;
    }

    if (count == 1) {
        int current = series[0];
        return (current >= 0) ? current : (current / 2);
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int n_vec = count - 1;

    size_t vlmax = __riscv_vsetvl_e32m8((size_t)n_vec);
    vint32m8_t vacc = __riscv_vmv_v_x_i32m8(0, vlmax);

    int i = 0;
    while (i + (int)vlmax <= n_vec) {
        const int32_t *base_cur = (const int32_t *)(series + (ptrdiff_t)i * (ptrdiff_t)stride);
        const int32_t *base_next = base_cur + stride;

        vint32m8_t vcur = __riscv_vlse32_v_i32m8(base_cur, byte_stride, vlmax);
        vint32m8_t vnext = __riscv_vlse32_v_i32m8(base_next, byte_stride, vlmax);

        vint32m8_t vdiff = __riscv_vsub_vv_i32m8(vnext, vcur, vlmax);
        vbool4_t m_cur_lt_next = __riscv_vmslt_vv_i32m8_b4(vcur, vnext, vlmax);
        vbool4_t m_diff_ge_pen = __riscv_vmsge_vx_i32m8_b4(vdiff, jump_penalty, vlmax);
        vbool4_t m_jump = __riscv_vmand_mm_b4(m_cur_lt_next, m_diff_ge_pen, vlmax);

        vbool4_t m_neg = __riscv_vmslt_vx_i32m8_b4(vcur, 0, vlmax);
        vint32m8_t vlsb = __riscv_vand_vx_i32m8(vcur, 1, vlmax);
        vbool4_t m_odd = __riscv_vmsne_vx_i32m8_b4(vlsb, 0, vlmax);
        vbool4_t m_add1 = __riscv_vmand_mm_b4(m_neg, m_odd, vlmax);
        vint32m8_t vcur_adj = __riscv_vadd_vx_i32m8_m(m_add1, vcur, 1, vlmax);
        vint32m8_t vhalf = __riscv_vsra_vx_i32m8(vcur_adj, 1, vlmax);

        vbool4_t m_nonjump = __riscv_vmnot_m_b4(m_jump, vlmax);
        vbool4_t m_ge0 = __riscv_vmsge_vx_i32m8_b4(vcur, 0, vlmax);
        vbool4_t m_pos = __riscv_vmand_mm_b4(m_nonjump, m_ge0, vlmax);
        vbool4_t m_use_half = __riscv_vmand_mm_b4(m_nonjump, m_neg, vlmax);

        vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vlmax);
        vint32m8_t vnegcur = __riscv_vsub_vv_i32m8(vzero, vcur, vlmax);

        vacc = __riscv_vadd_vv_i32m8_m(m_jump, vacc, vnegcur, vlmax);
        vacc = __riscv_vadd_vv_i32m8_m(m_pos, vacc, vcur, vlmax);
        vacc = __riscv_vadd_vv_i32m8_m(m_use_half, vacc, vhalf, vlmax);

        i += (int)vlmax;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, (size_t)1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m8_i32m1(vacc, vinit, vlmax);
    int32_t score = 0;
    __riscv_vse32_v_i32m1(&score, vred, (size_t)1);

    for (; i < n_vec; ++i) {
        int current = series[(ptrdiff_t)i * (ptrdiff_t)stride];
        int next = series[(ptrdiff_t)(i + 1) * (ptrdiff_t)stride];

        if (current < next && (next - current) >= jump_penalty) {
            score -= current;
        } else if (current >= 0) {
            score += current;
        } else {
            score += current / 2;
        }
    }

    {
        int current = series[(ptrdiff_t)(count - 1) * (ptrdiff_t)stride];
        if (current >= 0) {
            score += current;
        } else {
            score += current / 2;
        }
    }

    return (int)score;
}
