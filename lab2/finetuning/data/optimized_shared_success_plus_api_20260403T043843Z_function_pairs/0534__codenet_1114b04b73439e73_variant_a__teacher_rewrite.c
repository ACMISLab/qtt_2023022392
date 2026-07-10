/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0534
 * Dataset record id: teacher::codenet_1114b04b73439e73_variant_a::grounded_direct_v1
 * sample_id: codenet_1114b04b73439e73_variant_a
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
int strided_conditional_reduce(const int *a, int n, int stride, int penalty, int *track) {
    if (a == 0 || track == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int p = penalty;
    if (p < 0) {
        p = -p;
    }

    int running = 0;
    int best = 0;
    int has_best = 0;

    for (int i = 0; i < n; ++i) {
        int v = *(a + i * stride);

        if ((i & 3) == 0) {
            running += v;
        } else if (v > p) {
            running += v - p;
        } else {
            running -= (p - v);
        }

        if (running < v) {
            running = v;
        }

        if (i > 0 && track[i - 1] > running) {
            running += (track[i - 1] - running) / 2;
        }

        track[i] = running;

        if (!has_best || running > best) {
            best = running;
            has_best = 1;
        }
    }

    for (int i = n - 2; i >= 0; --i) {
        int relaxed = track[i + 1] - p;
        if (relaxed > track[i]) {
            track[i] = relaxed;
        }
        if (track[i] > best) {
            best = track[i];
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_conditional_reduce(const int *a, int n, int stride, int penalty, int *track)
{
    if (a == 0 || track == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int p = penalty;
    if (p < 0) {
        p = -p;
    }

    int running = 0;

    for (int i = 0; i < n; ++i) {
        int v = *(a + (ptrdiff_t)i * (ptrdiff_t)stride);

        if ((i & 3) == 0) {
            running += v;
        } else {
            running += v - p;
        }

        if (running < v) {
            running = v;
        }

        if (i > 0 && track[i - 1] > running) {
            running += (track[i - 1] - running) / 2;
        }

        track[i] = running;
    }

    for (int i = n - 2; i >= 0; --i) {
        int relaxed = track[i + 1] - p;
        if (relaxed > track[i]) {
            track[i] = relaxed;
        }
    }

    int best = track[0];
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(track + i, vl);
        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(best, vl);
        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(v, vinit, vl);
        best = __riscv_vmv_x_s_i32m1_i32(vred);
        i += (int)vl;
    }

    return best;
}
