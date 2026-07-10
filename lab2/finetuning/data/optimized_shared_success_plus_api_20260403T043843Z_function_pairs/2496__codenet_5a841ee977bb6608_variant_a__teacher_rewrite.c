/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2496
 * Dataset record id: teacher::codenet_5a841ee977bb6608_variant_a::grounded_direct_v1
 * sample_id: codenet_5a841ee977bb6608_variant_a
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
int longest_stride_presence_run(const int *nums, int nums_size, int max_value, int stride, int *present, int *prefix_score) {
    if (!nums || !present || !prefix_score || max_value < 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i <= max_value; ++i) {
        present[i] = 0;
        prefix_score[i] = 0;
    }

    for (int i = 0; i < nums_size; ++i) {
        int v = nums[i];
        if ((unsigned)v <= (unsigned)max_value) {
            present[v] = 1;
        }
    }

    int best_run = 0;
    for (int base = 0; base < stride && base <= max_value; ++base) {
        int run = 0;
        int score = 0;
        for (int idx = base; idx <= max_value; idx += stride) {
            if (*(present + idx)) {
                run += 1;
                score += idx * run;
                *(prefix_score + idx) = score;
                if (run > best_run) {
                    best_run = run;
                }
            } else {
                run = 0;
                score = 0;
                *(prefix_score + idx) = 0;
            }
        }
    }

    return best_run;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int longest_stride_presence_run(const int *nums, int nums_size, int max_value, int stride, int *present, int *prefix_score)
{
    if (!nums || !present || !prefix_score || max_value < 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    {
        int count = max_value + 1;
        int i = 0;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(present + i, zeros, vl);
            __riscv_vse32_v_i32m1(prefix_score + i, zeros, vl);
            i += (int)vl;
        }
    }

    for (int i = 0; i < nums_size; ++i) {
        int v = nums[i];
        if ((unsigned)v <= (unsigned)max_value) {
            present[v] = 1;
        }
    }

    int best_run = 0;
    for (int base = 0; base < stride && base <= max_value; ++base) {
        int run = 0;
        int score = 0;
        for (int idx = base; idx <= max_value; idx += stride) {
            if (present[idx]) {
                run += 1;
                score += idx * run;
                prefix_score[idx] = score;
                if (run > best_run) {
                    best_run = run;
                }
            } else {
                run = 0;
                score = 0;
                prefix_score[idx] = 0;
            }
        }
    }

    return best_run;
}
