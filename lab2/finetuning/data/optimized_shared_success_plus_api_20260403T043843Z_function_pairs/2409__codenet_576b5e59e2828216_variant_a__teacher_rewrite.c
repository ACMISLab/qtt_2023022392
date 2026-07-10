/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2409
 * Dataset record id: teacher::codenet_576b5e59e2828216_variant_a::grounded_direct_v1
 * sample_id: codenet_576b5e59e2828216_variant_a
 * split: train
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
int reduce_with_stride_and_clamp(const int *src, int n, int stride, int threshold, int *history) {
    if (src == 0 || history == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = 0;
    int running = 0;
    int best = 0;

    for (int i = 0; i < n; i += stride) {
        int x = *(src + i);

        if (x >= threshold) {
            running += x;
        } else if (x > 0) {
            running -= x;
        } else {
            running += (-x) / 2;
        }

        if ((x & 1) == 0 && running > 0) {
            running -= running / 4;
        }

        *(history + count) = running;
        if (count == 0 || *(history + count) > best) {
            best = *(history + count);
        }
        count++;
    }

    for (int k = count - 1; k >= 0; --k) {
        if (*(history + k) < 0) {
            best += *(history + k);
            break;
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_with_stride_and_clamp(const int *src, int n, int stride, int threshold, int *history)
{
    if (src == 0 || history == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = 0;
    int running = 0;
    for (int i = 0; i < n; i += stride) {
        int x = src[i];

        if (x >= threshold) {
            running += x;
        } else if (x > 0) {
            running -= x;
        } else {
            running += (-x) / 2;
        }

        if ((x & 1) == 0 && running > 0) {
            running -= running / 4;
        }

        history[count++] = running;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vmax = __riscv_vle32_v_i32m1((const int32_t *)history, vl);
    for (int i = (int)vl; i < count; ) {
        size_t vl2 = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(history + i), vl2);
        vmax = __riscv_vmax_vv_i32m1(vmax, v, vl2);
        i += (int)vl2;
    }

    const int32_t i32_min = (int32_t)0x80000000u;
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(i32_min, vl);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vinit, vl);
    int32_t best = 0;
    __riscv_vse32_v_i32m1(&best, vred, (size_t)1);

    for (int k = count - 1; k >= 0; --k) {
        if (history[k] < 0) {
            best += history[k];
            break;
        }
    }

    return best;
}
