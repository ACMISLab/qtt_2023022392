/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6575
 * Dataset record id: teacher::codenet_15ffad8c91d4a8d7_variant_a::typed_lane_retry_v1
 * sample_id: codenet_15ffad8c91d4a8d7_variant_a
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
int build_strided_filter_score(const int *input, int n, unsigned char *keep, int *prefix_keep)
{
    if (input == 0 || keep == 0 || prefix_keep == 0 || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        keep[i] = 1u;
    }
    keep[0] = 0u;

    int score = 0;
    for (int i = 1; i < n; ++i) {
        if (keep[i] != 0u) {
            int base = input[i];
            score += base;

            unsigned int step_seed = (unsigned int)base;
            step_seed ^= step_seed >> 3;
            int step = (int)(step_seed % 7u) + 1;

            for (int j = i + step; j < n; j += step) {
                int v = input[j];
                if (v <= base) {
                    keep[j] = 0u;
                } else if (((j - i) & 1) == 0) {
                    score += (v - base) & 3;
                } else {
                    score -= (v - base) & 1;
                }
            }
        }
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        if (*(keep + i) != 0u) {
            running += 1;
        }
        *(prefix_keep + i) = running;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_filter_score(const int *input, int n, unsigned char *keep, int *prefix_keep)
{
    if (input == 0 || keep == 0 || prefix_keep == 0 || n <= 0) {
        return 0;
    }

    {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
            __riscv_vse8_v_u8m8(keep + i, __riscv_vmv_v_x_u8m8(1, vl), vl);
            i += (int)vl;
        }
    }
    keep[0] = 0u;

    int score = 0;
    for (int i = 1; i < n; ++i) {
        if (keep[i] != 0u) {
            int base = input[i];
            score += base;

            unsigned int step_seed = (unsigned int)base;
            step_seed ^= step_seed >> 3;
            int step = (int)(step_seed % 7u) + 1;

            if (step == 1) {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
                vuint32m1_t vid_lsb = __riscv_vand_vx_u32m1(vid, 1u, vlmax);

                vint32m1_t v_score_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
                vuint8mf4_t v_zero_u8 = __riscv_vmv_v_x_u8mf4(0, vlmax);

                int j = i + 1;
                while (j < n) {
                    int remaining = n - j;
                    size_t active = (remaining > (int)vlmax) ? vlmax : (size_t)remaining;

                    vbool32_t m_active =
                        __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)active, vlmax);
                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, input + j, vlmax);

                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, base, vlmax);
                    vbool32_t m_le_active = __riscv_vmand_mm_b32(m_le, m_active, vlmax);
                    __riscv_vse8_v_u8mf4_m(m_le_active, keep + j, v_zero_u8, vlmax);

                    vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, base, vlmax);
                    vbool32_t m_gt_active = __riscv_vmand_mm_b32(m_gt, m_active, vlmax);

                    int parity0 = (j - i) & 1;
                    vbool32_t m_even =
                        __riscv_vmseq_vx_u32m1_b32(vid_lsb, (unsigned int)parity0, vlmax);
                    vbool32_t m_odd = __riscv_vmseq_vx_u32m1_b32(
                        vid_lsb, (unsigned int)(parity0 ^ 1), vlmax);

                    vbool32_t m_even_gt = __riscv_vmand_mm_b32(m_gt_active, m_even, vlmax);
                    vbool32_t m_odd_gt = __riscv_vmand_mm_b32(m_gt_active, m_odd, vlmax);

                    vint32m1_t delta = __riscv_vsub_vx_i32m1(v, base, vlmax);
                    vint32m1_t add_part = __riscv_vand_vx_i32m1(delta, 3, vlmax);
                    vint32m1_t sub_part = __riscv_vand_vx_i32m1(delta, 1, vlmax);
                    vint32m1_t neg_sub = __riscv_vrsub_vx_i32m1(sub_part, 0, vlmax);

                    v_score_acc =
                        __riscv_vadd_vv_i32m1_m(m_even_gt, v_score_acc, add_part, vlmax);
                    v_score_acc =
                        __riscv_vadd_vv_i32m1_m(m_odd_gt, v_score_acc, neg_sub, vlmax);

                    j += (int)active;
                }

                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(
                    v_score_acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
                score += __riscv_vmv_x_s_i32m1_i32(red);
            } else {
                for (int j = i + step; j < n; j += step) {
                    int v = input[j];
                    if (v <= base) {
                        keep[j] = 0u;
                    } else if (((j - i) & 1) == 0) {
                        score += (v - base) & 3;
                    } else {
                        score -= (v - base) & 1;
                    }
                }
            }
        }
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        if (keep[i] != 0u) {
            running += 1;
        }
        prefix_keep[i] = running;
    }

    return score;
}
