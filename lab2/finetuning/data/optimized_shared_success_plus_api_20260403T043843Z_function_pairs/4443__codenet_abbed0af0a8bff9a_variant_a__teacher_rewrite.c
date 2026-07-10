/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4443
 * Dataset record id: teacher::codenet_abbed0af0a8bff9a_variant_a::grounded_direct_v1
 * sample_id: codenet_abbed0af0a8bff9a_variant_a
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
int gapped_rank_refine(int *data, int n, int gap, int clamp, long long *score) {
    long long local_score = 0;
    int updates = 0;

    if (score) {
        *score = 0;
    }
    if (data == 0 || n <= 1 || gap <= 0) {
        return 0;
    }

    for (int i = gap; i < n; ++i) {
        int key = data[i];
        int j = i - gap;

        while (j >= 0 && data[j] > key) {
            int shifted = data[j];
            data[j + gap] = shifted;
            local_score += (long long)(shifted - key);
            j -= gap;
            updates++;
        }

        int insert_pos = j + gap;
        if (insert_pos != i) {
            data[insert_pos] = key;
        }

        if (i + gap < n) {
            int diff = data[i + gap] - data[i];
            if (diff > clamp) {
                data[i + gap] = data[i] + clamp;
                local_score += (long long)(diff - clamp);
                updates++;
            } else if (diff < -clamp) {
                data[i + gap] = data[i] - clamp;
                local_score += (long long)(-clamp - diff);
                updates++;
            }
        }

        local_score += (long long)data[i];
    }

    local_score += (long long)data[0];
    if (score) {
        *score = local_score;
    }
    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gapped_rank_refine(int *data, int n, int gap, int clamp, long long *score)
{
    long long local_score = 0;
    int updates = 0;

    if (score) {
        *score = 0;
    }
    if (data == 0 || n <= 1 || gap <= 0) {
        return 0;
    }

    if (gap == 1) {
        for (int i = 1; i < n; ++i) {
            int key = data[i];
            int j = i - 1;

            while (j >= 0 && data[j] > key) {
                local_score += (long long)(data[j] - key);
                --j;
                ++updates;
            }

            int insert_pos = j + 1;
            if (insert_pos != i) {
                int remaining = i - insert_pos;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    int offset = insert_pos + remaining - (int)vl;
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(data + offset), vl);
                    __riscv_vse32_v_i32m1((int32_t *)(data + offset + 1), v, vl);
                    remaining -= (int)vl;
                }
                data[insert_pos] = key;
            }

            if (i + 1 < n) {
                int diff = data[i + 1] - data[i];
                if (diff > clamp) {
                    data[i + 1] = data[i] + clamp;
                    local_score += (long long)(diff - clamp);
                    ++updates;
                } else if (diff < -clamp) {
                    data[i + 1] = data[i] - clamp;
                    local_score += (long long)(-clamp - diff);
                    ++updates;
                }
            }

            local_score += (long long)data[i];
        }
    } else {
        for (int i = gap; i < n; ++i) {
            int key = data[i];
            int j = i - gap;

            while (j >= 0 && data[j] > key) {
                int shifted = data[j];
                data[j + gap] = shifted;
                local_score += (long long)(shifted - key);
                j -= gap;
                ++updates;
            }

            int insert_pos = j + gap;
            if (insert_pos != i) {
                data[insert_pos] = key;
            }

            if (i + gap < n) {
                int diff = data[i + gap] - data[i];
                if (diff > clamp) {
                    data[i + gap] = data[i] + clamp;
                    local_score += (long long)(diff - clamp);
                    ++updates;
                } else if (diff < -clamp) {
                    data[i + gap] = data[i] - clamp;
                    local_score += (long long)(-clamp - diff);
                    ++updates;
                }
            }

            local_score += (long long)data[i];
        }
    }

    local_score += (long long)data[0];
    if (score) {
        *score = local_score;
    }
    return updates;
}
