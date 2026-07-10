/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1644
 * Dataset record id: teacher::codenet_3aaac799ded36ae7_variant_a::grounded_direct_v1
 * sample_id: codenet_3aaac799ded36ae7_variant_a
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
int stride_conditional_reduce(const int *src, int n, int stride, int w, int *history) {
    if (src == 0 || history == 0 || n <= 0 || stride <= 0 || w <= 0 || w > 30) {
        return -1;
    }

    int cost[31];
    int next_cost[31];

    for (int k = 1; k <= w; ++k) {
        cost[k] = k;
    }

    for (int i = 0; i < n; ++i) {
        int x = src[i * stride];
        next_cost[1] = cost[1] + (x >= 1 ? (x - 1) : (1 - x));

        for (int k = 2; k <= w; ++k) {
            int diff = x - k;
            if (diff < 0) {
                diff = -diff;
            }

            int keep_band = cost[k] + diff;
            int shift_band = next_cost[k - 1] + diff / 2 + (x > k ? 1 : 0);
            next_cost[k] = keep_band < shift_band ? keep_band : shift_band;
        }

        for (int k = 1; k <= w; ++k) {
            cost[k] = next_cost[k];
        }

        history[i] = cost[w];
    }

    int best = cost[1];
    for (int k = 2; k <= w; ++k) {
        if (cost[k] < best) {
            best = cost[k];
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_reduce(const int *src, int n, int stride, int w, int *history)
{
    if (src == 0 || history == 0 || n <= 0 || stride <= 0 || w <= 0 || w > 30) {
        return -1;
    }

    int cost[31];
    int next_cost[31];

    for (int k = 1; k <= w; ++k) {
        cost[k] = k;
    }

    const int *p = src;
    for (int i = 0; i < n; ++i, p += stride) {
        int x = *p;

        int diff1 = x - 1;
        if (diff1 < 0) diff1 = -diff1;
        next_cost[1] = cost[1] + diff1;

        for (int k = 2; k <= w; ++k) {
            int diff = x - k;
            if (diff < 0) diff = -diff;

            int keep_band = cost[k] + diff;
            int shift_band = next_cost[k - 1] + diff / 2 + (x > k ? 1 : 0);
            next_cost[k] = keep_band < shift_band ? keep_band : shift_band;
        }

        int k = 1;
        while (k <= w) {
            size_t avl = (size_t)(w - k + 1);
            size_t vl = __riscv_vsetvl_e32m1(avl);
            vint32m1_t vnc = __riscv_vle32_v_i32m1((const int32_t *)&next_cost[k], vl);
            __riscv_vse32_v_i32m1((int32_t *)&cost[k], vnc, vl);
            k += (int)vl;
        }

        history[i] = cost[w];
    }

    int best = cost[1];
    if (w > 1) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)w);
        vint32m1_t vmin = __riscv_vle32_v_i32m1((const int32_t *)&cost[1], vl);

        int k = 1 + (int)vl;
        for (; k + (int)vl <= w; k += (int)vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&cost[k], vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
        }

        vint32m1_t vmax_init = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vmax_init, vl);
        best = __riscv_vmv_x_s_i32m1_i32(vred);

        for (; k <= w; ++k) {
            if (cost[k] < best) best = cost[k];
        }
    }

    return best;
}
