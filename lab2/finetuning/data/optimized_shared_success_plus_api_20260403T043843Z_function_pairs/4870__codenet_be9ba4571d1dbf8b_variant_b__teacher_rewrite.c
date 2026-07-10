/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4870
 * Dataset record id: teacher::codenet_be9ba4571d1dbf8b_variant_b::grounded_direct_v1
 * sample_id: codenet_be9ba4571d1dbf8b_variant_b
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
int closest_triplet_in_neighborhood(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    int best_sum = matrix[0] + matrix[1] + matrix[2];
    int best_diff = target - best_sum;
    if (best_diff < 0) {
        best_diff = -best_diff;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int block[9];
            int p = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    block[p++] = matrix[base + dc];
                }
            }

            for (int i = 1; i < 9; ++i) {
                int v = block[i];
                int j = i - 1;
                while (j >= 0 && block[j] > v) {
                    block[j + 1] = block[j];
                    --j;
                }
                block[j + 1] = v;
            }

            int local_best = block[0] + block[1] + block[2];
            int local_diff = target - local_best;
            if (local_diff < 0) {
                local_diff = -local_diff;
            }

            for (int i = 0; i < 7; ++i) {
                int j = i + 1;
                int k = 8;
                while (j < k) {
                    int sum = block[i] + block[j] + block[k];
                    int diff = target - sum;
                    if (diff < 0) {
                        diff = -diff;
                    }

                    if (diff < local_diff) {
                        local_diff = diff;
                        local_best = sum;
                    }

                    if (sum < target) {
                        ++j;
                    } else if (sum > target) {
                        --k;
                    } else {
                        local_best = sum;
                        local_diff = 0;
                        j = k;
                    }
                }
            }

            if (local_diff < best_diff) {
                best_diff = local_diff;
                best_sum = local_best;
            }

            if (best_diff == 0) {
                return best_sum;
            }
        }
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int closest_triplet_in_neighborhood(const int *matrix, int rows, int cols, int target)
{
    if (matrix == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    size_t vl3 = __riscv_vsetvl_e32m1(3);

    vint32m1_t init_vec = __riscv_vle32_v_i32m1((const int32_t *)matrix, vl3);
    vint32m1_t zero_acc = __riscv_vmv_v_x_i32m1(0, vl3);
    vint32m1_t init_sum_vec = __riscv_vredsum_vs_i32m1_i32m1(init_vec, zero_acc, vl3);
    int best_sum = __riscv_vmv_x_s_i32m1_i32(init_sum_vec);
    int best_diff = target - best_sum;
    if (best_diff < 0) {
        best_diff = -best_diff;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int block[9];
            int p = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols + (c - 1);
                vint32m1_t row_vec = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base), vl3);
                __riscv_vse32_v_i32m1((int32_t *)&block[p], row_vec, vl3);
                p += 3;
            }

            for (int i = 1; i < 9; ++i) {
                int v = block[i];
                int j = i - 1;
                while (j >= 0 && block[j] > v) {
                    block[j + 1] = block[j];
                    --j;
                }
                block[j + 1] = v;
            }

            vint32m1_t local_vec = __riscv_vle32_v_i32m1((const int32_t *)block, vl3);
            vint32m1_t local_sum_vec = __riscv_vredsum_vs_i32m1_i32m1(local_vec, zero_acc, vl3);
            int local_best = __riscv_vmv_x_s_i32m1_i32(local_sum_vec);
            int local_diff = target - local_best;
            if (local_diff < 0) {
                local_diff = -local_diff;
            }

            for (int i = 0; i < 7; ++i) {
                int j = i + 1;
                int k = 8;
                while (j < k) {
                    int sum = block[i] + block[j] + block[k];
                    int diff = target - sum;
                    if (diff < 0) {
                        diff = -diff;
                    }

                    if (diff < local_diff) {
                        local_diff = diff;
                        local_best = sum;
                    }

                    if (sum < target) {
                        ++j;
                    } else if (sum > target) {
                        --k;
                    } else {
                        local_best = sum;
                        local_diff = 0;
                        j = k;
                    }
                }
            }

            if (local_diff < best_diff) {
                best_diff = local_diff;
                best_sum = local_best;
            }

            if (best_diff == 0) {
                return best_sum;
            }
        }
    }

    return best_sum;
}
