/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4113
 * Dataset record id: teacher::codenet_9e13927d7b80dc59_variant_a::grounded_direct_v1
 * sample_id: codenet_9e13927d7b80dc59_variant_a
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
int hex_stride_accumulate(const int *values, int n, int value_stride,
                          unsigned int *hist, int hist_len,
                          int *scores)
{
    int i = 0;
    int total = 0;

    if (!values || !hist || !scores) return 0;
    if (n <= 0 || value_stride <= 0 || hist_len <= 0) return 0;

    while (i < n) {
        int x = values[i * value_stride];
        unsigned int q = (unsigned int)x;
        int s = 0;
        int step = 1;

        if (x < 0) {
            q = 0u - q;
            s += 5;
        }

        if (q == 0u) {
            hist[0] += 1u;
            s += 1;
        } else {
            while (q != 0u) {
                unsigned int r = q % 16u;
                int bucket = (int)r;

                if (bucket < hist_len) {
                    if (r < 10u) {
                        hist[bucket] += (unsigned int)step;
                        s += bucket;
                    } else {
                        hist[bucket] += (unsigned int)(step + 1);
                        s += bucket * 2;
                    }
                } else {
                    s -= bucket;
                }

                q /= 16u;
                if (step < 4) {
                    step += 1;
                }
            }
        }

        scores[i] = s;
        total += s;
        i += 1;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int hex_stride_accumulate(const int *values, int n, int value_stride, unsigned int *hist, int hist_len, int *scores)
{
    if (!values || !hist || !scores) return 0;
    if (n <= 0 || value_stride <= 0 || hist_len <= 0) return 0;

    const int hcap = (hist_len < 16) ? hist_len : 16;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vtotal_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h1 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h3 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h4 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h5 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h6 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h7 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h8 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h9 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h10 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h11 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h12 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h13 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h14 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t h15 = __riscv_vmv_v_x_i32m1(0, vlmax);

    const ptrdiff_t byte_stride = (ptrdiff_t)value_stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int *base = values + (ptrdiff_t)i * (ptrdiff_t)value_stride;
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vuint32m1_t vu = __riscv_vlse32_v_u32m1((const uint32_t *)base, byte_stride, vl);

        const vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vone_i = __riscv_vmv_v_x_i32m1(1, vl);
        const vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vint32m1_t vs = __riscv_vmerge_vxm_i32m1(vzero_i, 5, m_neg, vl);

        vuint32m1_t signmask = __riscv_vmerge_vxm_u32m1(vzero_u, 0xFFFFFFFFu, m_neg, vl);
        vuint32m1_t vq = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vu, signmask, vl), signmask, vl);

        vbool32_t m_q0 = __riscv_vmseq_vx_u32m1_b32(vq, 0, vl);
        vint32m1_t v_q0_1 = __riscv_vmerge_vxm_i32m1(vzero_i, 1, m_q0, vl);
        vs = __riscv_vadd_vv_i32m1(vs, v_q0_1, vl);
        h0 = __riscv_vadd_vv_i32m1(h0, v_q0_1, vl);

        vint32m1_t vstep = __riscv_vmv_v_x_i32m1(1, vl);

        for (int iter = 0; iter < 8; ++iter) {
            vbool32_t m_active = __riscv_vmsne_vx_u32m1_b32(vq, 0, vl);
            vuint32m1_t vr = __riscv_vand_vx_u32m1(vq, 0xF, vl);
            vint32m1_t vstep_plus1 = __riscv_vadd_vv_i32m1(vstep, vone_i, vl);

            vbool32_t m0 = __riscv_vmseq_vx_u32m1_b32(vr, 0u, vl);
            m0 = __riscv_vmand_mm_b32(m0, m_active, vl);
            if (hcap > 0) {
                h0 = __riscv_vadd_vv_i32m1(h0, __riscv_vmul_vv_i32m1(vstep, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m0, vl), vl), vl);
            }

            vbool32_t m1 = __riscv_vmseq_vx_u32m1_b32(vr, 1u, vl);
            m1 = __riscv_vmand_mm_b32(m1, m_active, vl);
            if (hcap > 1) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m1, vl), vl);
                h1 = __riscv_vadd_vv_i32m1(h1, __riscv_vmul_vv_i32m1(vstep, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m1, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m1, vl), vl);
            }

            vbool32_t m2 = __riscv_vmseq_vx_u32m1_b32(vr, 2u, vl);
            m2 = __riscv_vmand_mm_b32(m2, m_active, vl);
            if (hcap > 2) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 2, m2, vl), vl);
                h2 = __riscv_vadd_vv_i32m1(h2, __riscv_vmul_vv_i32m1(vstep, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m2, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 2, m2, vl), vl);
            }

            vbool32_t m3 = __riscv_vmseq_vx_u32m1_b32(vr, 3u, vl);
            m3 = __riscv_vmand_mm_b32(m3, m_active, vl);
            if (hcap > 3) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 3, m3, vl), vl);
                h3 = __riscv_vadd_vv_i32m1(h3, __riscv_vmul_vv_i32m1(vstep, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m3, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 3, m3, vl), vl);
            }

            vbool32_t m4 = __riscv_vmseq_vx_u32m1_b32(vr, 4u, vl);
            m4 = __riscv_vmand_mm_b32(m4, m_active, vl);
            if (hcap > 4) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 4, m4, vl), vl);
                h4 = __riscv_vadd_vv_i32m1(h4, __riscv_vmul_vv_i32m1(vstep, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m4, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 4, m4, vl), vl);
            }

            vbool32_t m5 = __riscv_vmseq_vx_u32m1_b32(vr, 5u, vl);
            m5 = __riscv_vmand_mm_b32(m5, m_active, vl);
            if (hcap > 5) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 5, m5, vl), vl);
                h5 = __riscv_vadd_vv_i32m1(h5, __riscv_vmul_vv_i32m1(vstep, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m5, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 5, m5, vl), vl);
            }

            vbool32_t m6 = __riscv_vmseq_vx_u32m1_b32(vr, 6u, vl);
            m6 = __riscv_vmand_mm_b32(m6, m_active, vl);
            if (hcap > 6) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 6, m6, vl), vl);
                h6 = __riscv_vadd_vv_i32m1(h6, __riscv_vmul_vv_i32m1(vstep, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m6, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 6, m6, vl), vl);
            }

            vbool32_t m7 = __riscv_vmseq_vx_u32m1_b32(vr, 7u, vl);
            m7 = __riscv_vmand_mm_b32(m7, m_active, vl);
            if (hcap > 7) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 7, m7, vl), vl);
                h7 = __riscv_vadd_vv_i32m1(h7, __riscv_vmul_vv_i32m1(vstep, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m7, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 7, m7, vl), vl);
            }

            vbool32_t m8 = __riscv_vmseq_vx_u32m1_b32(vr, 8u, vl);
            m8 = __riscv_vmand_mm_b32(m8, m_active, vl);
            if (hcap > 8) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 8, m8, vl), vl);
                h8 = __riscv_vadd_vv_i32m1(h8, __riscv_vmul_vv_i32m1(vstep, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m8, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 8, m8, vl), vl);
            }

            vbool32_t m9 = __riscv_vmseq_vx_u32m1_b32(vr, 9u, vl);
            m9 = __riscv_vmand_mm_b32(m9, m_active, vl);
            if (hcap > 9) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 9, m9, vl), vl);
                h9 = __riscv_vadd_vv_i32m1(h9, __riscv_vmul_vv_i32m1(vstep, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m9, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 9, m9, vl), vl);
            }

            vbool32_t m10 = __riscv_vmseq_vx_u32m1_b32(vr, 10u, vl);
            m10 = __riscv_vmand_mm_b32(m10, m_active, vl);
            if (hcap > 10) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 20, m10, vl), vl);
                h10 = __riscv_vadd_vv_i32m1(h10, __riscv_vmul_vv_i32m1(vstep_plus1, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m10, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 10, m10, vl), vl);
            }

            vbool32_t m11 = __riscv_vmseq_vx_u32m1_b32(vr, 11u, vl);
            m11 = __riscv_vmand_mm_b32(m11, m_active, vl);
            if (hcap > 11) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 22, m11, vl), vl);
                h11 = __riscv_vadd_vv_i32m1(h11, __riscv_vmul_vv_i32m1(vstep_plus1, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m11, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 11, m11, vl), vl);
            }

            vbool32_t m12 = __riscv_vmseq_vx_u32m1_b32(vr, 12u, vl);
            m12 = __riscv_vmand_mm_b32(m12, m_active, vl);
            if (hcap > 12) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 24, m12, vl), vl);
                h12 = __riscv_vadd_vv_i32m1(h12, __riscv_vmul_vv_i32m1(vstep_plus1, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m12, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 12, m12, vl), vl);
            }

            vbool32_t m13 = __riscv_vmseq_vx_u32m1_b32(vr, 13u, vl);
            m13 = __riscv_vmand_mm_b32(m13, m_active, vl);
            if (hcap > 13) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 26, m13, vl), vl);
                h13 = __riscv_vadd_vv_i32m1(h13, __riscv_vmul_vv_i32m1(vstep_plus1, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m13, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 13, m13, vl), vl);
            }

            vbool32_t m14 = __riscv_vmseq_vx_u32m1_b32(vr, 14u, vl);
            m14 = __riscv_vmand_mm_b32(m14, m_active, vl);
            if (hcap > 14) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 28, m14, vl), vl);
                h14 = __riscv_vadd_vv_i32m1(h14, __riscv_vmul_vv_i32m1(vstep_plus1, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m14, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 14, m14, vl), vl);
            }

            vbool32_t m15 = __riscv_vmseq_vx_u32m1_b32(vr, 15u, vl);
            m15 = __riscv_vmand_mm_b32(m15, m_active, vl);
            if (hcap > 15) {
                vs = __riscv_vadd_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 30, m15, vl), vl);
                h15 = __riscv_vadd_vv_i32m1(h15, __riscv_vmul_vv_i32m1(vstep_plus1, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m15, vl), vl), vl);
            } else {
                vs = __riscv_vsub_vv_i32m1(vs, __riscv_vmerge_vxm_i32m1(vzero_i, 15, m15, vl), vl);
            }

            vq = __riscv_vsrl_vx_u32m1(vq, 4, vl);

            vbool32_t m_step_lt4 = __riscv_vmslt_vx_i32m1_b32(vstep, 4, vl);
            vbool32_t m_step_inc = __riscv_vmand_mm_b32(m_active, m_step_lt4, vl);
            vstep = __riscv_vadd_vv_i32m1(vstep, __riscv_vmerge_vxm_i32m1(vzero_i, 1, m_step_inc, vl), vl);
        }

        __riscv_vse32_v_i32m1(scores + i, vs, vl);
        vtotal_acc = __riscv_vadd_vv_i32m1(vtotal_acc, vs, vl);
        i += (int)vl;
    }

    const vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred_total = __riscv_vredsum_vs_i32m1_i32m1(vtotal_acc, vzero2, vlmax);
    int total = __riscv_vmv_x_s_i32m1_i32(vred_total);

    if (hcap > 0) {
        hist[0] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h0, vzero2, vlmax));
    }
    if (hcap > 1) {
        hist[1] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h1, vzero2, vlmax));
    }
    if (hcap > 2) {
        hist[2] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h2, vzero2, vlmax));
    }
    if (hcap > 3) {
        hist[3] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h3, vzero2, vlmax));
    }
    if (hcap > 4) {
        hist[4] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h4, vzero2, vlmax));
    }
    if (hcap > 5) {
        hist[5] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h5, vzero2, vlmax));
    }
    if (hcap > 6) {
        hist[6] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h6, vzero2, vlmax));
    }
    if (hcap > 7) {
        hist[7] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h7, vzero2, vlmax));
    }
    if (hcap > 8) {
        hist[8] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h8, vzero2, vlmax));
    }
    if (hcap > 9) {
        hist[9] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h9, vzero2, vlmax));
    }
    if (hcap > 10) {
        hist[10] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h10, vzero2, vlmax));
    }
    if (hcap > 11) {
        hist[11] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h11, vzero2, vlmax));
    }
    if (hcap > 12) {
        hist[12] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h12, vzero2, vlmax));
    }
    if (hcap > 13) {
        hist[13] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h13, vzero2, vlmax));
    }
    if (hcap > 14) {
        hist[14] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h14, vzero2, vlmax));
    }
    if (hcap > 15) {
        hist[15] += (unsigned int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(h15, vzero2, vlmax));
    }

    return total;
}
