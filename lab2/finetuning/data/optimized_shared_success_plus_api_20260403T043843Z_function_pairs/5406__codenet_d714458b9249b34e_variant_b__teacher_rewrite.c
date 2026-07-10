/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5406
 * Dataset record id: teacher::codenet_d714458b9249b34e_variant_b::grounded_direct_v1
 * sample_id: codenet_d714458b9249b34e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
int majority_neighborhood_filter(const int *src, int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int changed = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;

            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[idx] = src[idx];
                continue;
            }

            int candidate = 0;
            int vote = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int v = src[base + (c + dc)];
                    if (vote == 0) {
                        candidate = v;
                        vote = 1;
                    } else if (v == candidate) {
                        ++vote;
                    } else {
                        --vote;
                    }
                }
            }

            int freq = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    if (src[base + (c + dc)] == candidate) {
                        ++freq;
                    }
                }
            }

            int out = (freq >= 5) ? candidate : src[idx];
            dst[idx] = out;
            if (out != src[idx]) {
                ++changed;
            }
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int majority_neighborhood_filter(const int *src, int *dst, int rows, int cols)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    size_t total = (size_t)rows * (size_t)cols;
    size_t pos = 0;
    while (pos < total) {
        size_t vl = __riscv_vsetvl_e32m1(total - pos);
        vint32m1_t v = __riscv_vle32_v_i32m1(src + pos, vl);
        __riscv_vse32_v_i32m1(dst + pos, v, vl);
        pos += vl;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vchanged = vzero;

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_m1 = src + (r - 1) * cols;
        const int *row_0 = src + r * cols;
        const int *row_p1 = src + (r + 1) * cols;
        int *dst_row = dst + r * cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v_tl = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
            vint32m1_t v_tm = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t v_tr = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);
            vint32m1_t v_ml = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
            vint32m1_t v_mm = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t v_mr = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);
            vint32m1_t v_bl = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
            vint32m1_t v_bm = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t v_br = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);

            vint32m1_t vcand = vzero;
            vint32m1_t vvote = vzero;

            vbool32_t mv0 = __riscv_vmseq_vx_i32m1_b32(vvote, 0, vl);
            vcand = __riscv_vmerge_vvm_i32m1(vcand, v_tl, mv0, vl);
            vvote = __riscv_vmerge_vvm_i32m1(vvote, vone, mv0, vl);
            vbool32_t m_not0 = __riscv_vmnot_m_b32(mv0, vl);
            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(v_tl, vcand, vl);
            vbool32_t minc = __riscv_vmand_mm_b32(m_not0, meq, vl);
            vbool32_t mdec = __riscv_vmand_mm_b32(m_not0, __riscv_vmnot_m_b32(meq, vl), vl);
            vvote = __riscv_vadd_vx_i32m1_m(minc, vvote, 1, vl);
            vvote = __riscv_vsub_vx_i32m1_m(mdec, vvote, 1, vl);

            mv0 = __riscv_vmseq_vx_i32m1_b32(vvote, 0, vl);
            vcand = __riscv_vmerge_vvm_i32m1(vcand, v_tm, mv0, vl);
            vvote = __riscv_vmerge_vvm_i32m1(vvote, vone, mv0, vl);
            m_not0 = __riscv_vmnot_m_b32(mv0, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(v_tm, vcand, vl);
            minc = __riscv_vmand_mm_b32(m_not0, meq, vl);
            mdec = __riscv_vmand_mm_b32(m_not0, __riscv_vmnot_m_b32(meq, vl), vl);
            vvote = __riscv_vadd_vx_i32m1_m(minc, vvote, 1, vl);
            vvote = __riscv_vsub_vx_i32m1_m(mdec, vvote, 1, vl);

            mv0 = __riscv_vmseq_vx_i32m1_b32(vvote, 0, vl);
            vcand = __riscv_vmerge_vvm_i32m1(vcand, v_tr, mv0, vl);
            vvote = __riscv_vmerge_vvm_i32m1(vvote, vone, mv0, vl);
            m_not0 = __riscv_vmnot_m_b32(mv0, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(v_tr, vcand, vl);
            minc = __riscv_vmand_mm_b32(m_not0, meq, vl);
            mdec = __riscv_vmand_mm_b32(m_not0, __riscv_vmnot_m_b32(meq, vl), vl);
            vvote = __riscv_vadd_vx_i32m1_m(minc, vvote, 1, vl);
            vvote = __riscv_vsub_vx_i32m1_m(mdec, vvote, 1, vl);

            mv0 = __riscv_vmseq_vx_i32m1_b32(vvote, 0, vl);
            vcand = __riscv_vmerge_vvm_i32m1(vcand, v_ml, mv0, vl);
            vvote = __riscv_vmerge_vvm_i32m1(vvote, vone, mv0, vl);
            m_not0 = __riscv_vmnot_m_b32(mv0, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(v_ml, vcand, vl);
            minc = __riscv_vmand_mm_b32(m_not0, meq, vl);
            mdec = __riscv_vmand_mm_b32(m_not0, __riscv_vmnot_m_b32(meq, vl), vl);
            vvote = __riscv_vadd_vx_i32m1_m(minc, vvote, 1, vl);
            vvote = __riscv_vsub_vx_i32m1_m(mdec, vvote, 1, vl);

            mv0 = __riscv_vmseq_vx_i32m1_b32(vvote, 0, vl);
            vcand = __riscv_vmerge_vvm_i32m1(vcand, v_mm, mv0, vl);
            vvote = __riscv_vmerge_vvm_i32m1(vvote, vone, mv0, vl);
            m_not0 = __riscv_vmnot_m_b32(mv0, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(v_mm, vcand, vl);
            minc = __riscv_vmand_mm_b32(m_not0, meq, vl);
            mdec = __riscv_vmand_mm_b32(m_not0, __riscv_vmnot_m_b32(meq, vl), vl);
            vvote = __riscv_vadd_vx_i32m1_m(minc, vvote, 1, vl);
            vvote = __riscv_vsub_vx_i32m1_m(mdec, vvote, 1, vl);

            mv0 = __riscv_vmseq_vx_i32m1_b32(vvote, 0, vl);
            vcand = __riscv_vmerge_vvm_i32m1(vcand, v_mr, mv0, vl);
            vvote = __riscv_vmerge_vvm_i32m1(vvote, vone, mv0, vl);
            m_not0 = __riscv_vmnot_m_b32(mv0, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(v_mr, vcand, vl);
            minc = __riscv_vmand_mm_b32(m_not0, meq, vl);
            mdec = __riscv_vmand_mm_b32(m_not0, __riscv_vmnot_m_b32(meq, vl), vl);
            vvote = __riscv_vadd_vx_i32m1_m(minc, vvote, 1, vl);
            vvote = __riscv_vsub_vx_i32m1_m(mdec, vvote, 1, vl);

            mv0 = __riscv_vmseq_vx_i32m1_b32(vvote, 0, vl);
            vcand = __riscv_vmerge_vvm_i32m1(vcand, v_bl, mv0, vl);
            vvote = __riscv_vmerge_vvm_i32m1(vvote, vone, mv0, vl);
            m_not0 = __riscv_vmnot_m_b32(mv0, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(v_bl, vcand, vl);
            minc = __riscv_vmand_mm_b32(m_not0, meq, vl);
            mdec = __riscv_vmand_mm_b32(m_not0, __riscv_vmnot_m_b32(meq, vl), vl);
            vvote = __riscv_vadd_vx_i32m1_m(minc, vvote, 1, vl);
            vvote = __riscv_vsub_vx_i32m1_m(mdec, vvote, 1, vl);

            mv0 = __riscv_vmseq_vx_i32m1_b32(vvote, 0, vl);
            vcand = __riscv_vmerge_vvm_i32m1(vcand, v_bm, mv0, vl);
            vvote = __riscv_vmerge_vvm_i32m1(vvote, vone, mv0, vl);
            m_not0 = __riscv_vmnot_m_b32(mv0, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(v_bm, vcand, vl);
            minc = __riscv_vmand_mm_b32(m_not0, meq, vl);
            mdec = __riscv_vmand_mm_b32(m_not0, __riscv_vmnot_m_b32(meq, vl), vl);
            vvote = __riscv_vadd_vx_i32m1_m(minc, vvote, 1, vl);
            vvote = __riscv_vsub_vx_i32m1_m(mdec, vvote, 1, vl);

            mv0 = __riscv_vmseq_vx_i32m1_b32(vvote, 0, vl);
            vcand = __riscv_vmerge_vvm_i32m1(vcand, v_br, mv0, vl);
            vvote = __riscv_vmerge_vvm_i32m1(vvote, vone, mv0, vl);
            m_not0 = __riscv_vmnot_m_b32(mv0, vl);
            meq = __riscv_vmseq_vv_i32m1_b32(v_br, vcand, vl);
            minc = __riscv_vmand_mm_b32(m_not0, meq, vl);
            mdec = __riscv_vmand_mm_b32(m_not0, __riscv_vmnot_m_b32(meq, vl), vl);
            vvote = __riscv_vadd_vx_i32m1_m(minc, vvote, 1, vl);
            vvote = __riscv_vsub_vx_i32m1_m(mdec, vvote, 1, vl);

            vint32m1_t vfreq = __riscv_vmv_v_x_i32m1(0, vl);
            vfreq = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(v_tl, vcand, vl), vfreq, 1, vl);
            vfreq = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(v_tm, vcand, vl), vfreq, 1, vl);
            vfreq = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(v_tr, vcand, vl), vfreq, 1, vl);
            vfreq = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(v_ml, vcand, vl), vfreq, 1, vl);
            vfreq = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(v_mm, vcand, vl), vfreq, 1, vl);
            vfreq = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(v_mr, vcand, vl), vfreq, 1, vl);
            vfreq = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(v_bl, vcand, vl), vfreq, 1, vl);
            vfreq = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(v_bm, vcand, vl), vfreq, 1, vl);
            vfreq = __riscv_vadd_vx_i32m1_m(__riscv_vmseq_vv_i32m1_b32(v_br, vcand, vl), vfreq, 1, vl);

            vbool32_t m_major = __riscv_vmsge_vx_i32m1_b32(vfreq, 5, vl);
            vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v_mm, vcand, m_major, vl);
            __riscv_vse32_v_i32m1(dst_row + c, v_out, vl);

            vbool32_t m_changed = __riscv_vmsne_vv_i32m1_b32(v_out, v_mm, vl);
            vchanged = __riscv_vadd_vx_i32m1_m(m_changed, vchanged, 1, vl);

            c += (int)vl;
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vchanged, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
