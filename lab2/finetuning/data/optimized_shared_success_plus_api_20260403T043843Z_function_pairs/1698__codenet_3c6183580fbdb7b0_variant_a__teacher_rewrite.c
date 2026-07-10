/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1698
 * Dataset record id: teacher::codenet_3c6183580fbdb7b0_variant_a::grounded_direct_v1
 * sample_id: codenet_3c6183580fbdb7b0_variant_a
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
int fused_strided_subset_score(const int *data, int n, int stride, int choose, int threshold, int *dp)
{
    if (data == 0 || dp == 0 || n <= 0 || stride <= 0 || choose < 0) {
        return -1;
    }

    dp[0] = 1;
    for (int k = 1; k <= choose; ++k) {
        dp[k] = 0;
    }

    int sample_idx = 0;
    int score = 0;

    for (int i = 0; i < n; i += stride, ++sample_idx) {
        int v = data[i];

        for (int k = choose; k > 0; --k) {
            int carry = dp[k - 1];
            if (v >= threshold) {
                dp[k] += carry;
            } else if (((sample_idx + k) & 1) == 0) {
                dp[k] += carry / 2;
            }
        }

        if ((v & 1) == 0) {
            score += v;
        } else {
            score -= v;
        }
    }

    for (int k = 1; k <= choose; ++k) {
        score += dp[k];
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fused_strided_subset_score(const int *data, int n, int stride, int choose, int threshold, int *dp)
{
    if (data == 0 || dp == 0 || n <= 0 || stride <= 0 || choose < 0) {
        return -1;
    }

    dp[0] = 1;
    for (int k = 1; k <= choose; ++k) {
        dp[k] = 0;
    }

    int score = 0;
    int sample_idx = 0;

    const int *p = data;
    for (int i = 0; i < n; i += stride, ++sample_idx) {
        int v = *p;
        p += stride;

        if (choose > 0) {
            if (v >= threshold) {
                int k = choose;
                while (k > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)k);
                    int k0 = k - (int)vl + 1;

                    vint32m1_t vdp = __riscv_vle32_v_i32m1((const int32_t *)(dp + k0), vl);
                    vint32m1_t vcarry = __riscv_vle32_v_i32m1((const int32_t *)(dp + k0 - 1), vl);
                    vdp = __riscv_vadd_vv_i32m1(vdp, vcarry, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dp + k0), vdp, vl);

                    k = k0 - 1;
                }
            } else {
                const uint32_t parity = (uint32_t)(sample_idx & 1);
                int k = choose;
                while (k > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)k);
                    int k0 = k - (int)vl + 1;

                    vint32m1_t vdp = __riscv_vle32_v_i32m1((const int32_t *)(dp + k0), vl);
                    vint32m1_t vcarry = __riscv_vle32_v_i32m1((const int32_t *)(dp + k0 - 1), vl);
                    vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vcarry, 1, vl);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k0, vl);
                    vuint32m1_t vpar = __riscv_vand_vx_u32m1(vk, 1u, vl);
                    vbool32_t mask = __riscv_vmseq_vx_u32m1_b32(vpar, parity, vl);

                    vdp = __riscv_vadd_vv_i32m1_m(mask, vdp, vhalf, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(dp + k0), vdp, vl);

                    k = k0 - 1;
                }
            }
        }

        if ((v & 1) == 0) {
            score += v;
        } else {
            score -= v;
        }
    }

    for (int k = 1; k <= choose; ++k) {
        score += dp[k];
    }

    return score;
}
