/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3213
 * Dataset record id: teacher::codenet_79b756645f5f0770_variant_a::grounded_direct_v1
 * sample_id: codenet_79b756645f5f0770_variant_a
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
int check_stride_activation(const int *values, int length, int stride, int threshold, int *activated) {
    if (values == 0 || activated == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        activated[i] = 0;
    }

    for (int i = 0; i < length; i += stride) {
        const int *cur_ptr = values + i;
        if (*cur_ptr >= threshold) {
            activated[i] = 1;
        } else if (i >= stride) {
            const int *prev_ptr = values + (i - stride);
            if (activated[i - stride] == 1 && (*cur_ptr + *prev_ptr) >= threshold) {
                activated[i] = 1;
            }
        }
    }

    int active_count = 0;
    int slot_count = 0;
    for (int i = 0; i < length; i += stride) {
        slot_count++;
        if (activated[i] == 1) {
            active_count++;
        }
    }

    return active_count == slot_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_stride_activation(const int *values, int length, int stride, int threshold, int *activated)
{
    if (values == 0 || activated == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(activated + i), vz, vl);
        i += (int)vl;
    }

    int active_count = 0;
    int slot_count = 0;
    for (int idx = 0; idx < length; idx += stride) {
        slot_count++;
        int act = 0;
        const int cur = values[idx];
        if (cur >= threshold) {
            act = 1;
        } else if (idx >= stride) {
            if (activated[idx - stride] == 1 && (cur + values[idx - stride]) >= threshold) {
                act = 1;
            }
        }
        activated[idx] = act;
        active_count += act;
    }

    return active_count == slot_count;
}
