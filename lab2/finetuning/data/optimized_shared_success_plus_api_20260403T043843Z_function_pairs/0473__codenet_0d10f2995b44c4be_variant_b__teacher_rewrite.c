/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0473
 * Dataset record id: teacher::codenet_0d10f2995b44c4be_variant_b::grounded_direct_v1
 * sample_id: codenet_0d10f2995b44c4be_variant_b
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
int match_neighborhood_histogram_signature(const int *a, const int *b, int rows, int cols, int radius, int tolerance)
{
    if (a == 0 || b == 0 || radius < 1 || tolerance < 0) {
        return 0;
    }
    if (rows <= 2 * radius || cols <= 2 * radius) {
        return 0;
    }

    for (int r = radius; r < rows - radius; ++r) {
        int hist_a[16] = {0};
        int hist_b[16] = {0};

        for (int c = radius; c < cols - radius; ++c) {
            int sum_a = 0;
            int sum_b = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int row_offset = (r + dr) * cols;
                for (int dc = -radius; dc <= radius; ++dc) {
                    int idx = row_offset + (c + dc);
                    sum_a += a[idx];
                    sum_b += b[idx];
                }
            }

            int bucket_a = sum_a % 16;
            int bucket_b = sum_b % 16;
            if (bucket_a < 0) bucket_a += 16;
            if (bucket_b < 0) bucket_b += 16;

            hist_a[bucket_a]++;
            hist_b[bucket_b]++;
        }

        for (int i = 0; i < 16; ++i) {
            if ((hist_a[i] == 0) != (hist_b[i] == 0)) {
                return 0;
            }
        }

        int sorted_a[16];
        int sorted_b[16];
        for (int i = 0; i < 16; ++i) {
            sorted_a[i] = hist_a[i];
            sorted_b[i] = hist_b[i];
        }

        for (int i = 1; i < 16; ++i) {
            int key_a = sorted_a[i];
            int key_b = sorted_b[i];
            int j = i - 1;

            while (j >= 0 && sorted_a[j] > key_a) {
                sorted_a[j + 1] = sorted_a[j];
                j--;
            }
            sorted_a[j + 1] = key_a;

            j = i - 1;
            while (j >= 0 && sorted_b[j] > key_b) {
                sorted_b[j + 1] = sorted_b[j];
                j--;
            }
            sorted_b[j + 1] = key_b;
        }

        for (int i = 0; i < 16; ++i) {
            int diff = sorted_a[i] - sorted_b[i];
            if (diff < 0) diff = -diff;
            if (diff > tolerance) {
                return 0;
            }
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int match_neighborhood_histogram_signature(const int *a, const int *b, int rows, int cols, int radius, int tolerance)
{
    if (a == 0 || b == 0 || radius < 1 || tolerance < 0) {
        return 0;
    }
    if (rows <= 2 * radius || cols <= 2 * radius) {
        return 0;
    }

    int window = 2 * radius + 1;

    for (int r = radius; r < rows - radius; ++r) {
        int hist_a[16] = {0};
        int hist_b[16] = {0};

        for (int c = radius; c < cols - radius; ++c) {
            int sum_a = 0;
            int sum_b = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int row_offset = (r + dr) * cols;
                int base_idx = row_offset + (c - radius);
                int remaining = window;
                int offset = 0;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + base_idx + offset), vl);
                    vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b + base_idx + offset), vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vsa = __riscv_vredsum_vs_i32m1_i32m1(va, vzero, vl);
                    vint32m1_t vsb = __riscv_vredsum_vs_i32m1_i32m1(vb, vzero, vl);
                    sum_a += (int)__riscv_vmv_x_s_i32m1_i32(vsa);
                    sum_b += (int)__riscv_vmv_x_s_i32m1_i32(vsb);
                    offset += (int)vl;
                    remaining -= (int)vl;
                }
            }

            int bucket_a = sum_a % 16;
            int bucket_b = sum_b % 16;
            if (bucket_a < 0) bucket_a += 16;
            if (bucket_b < 0) bucket_b += 16;

            hist_a[bucket_a]++;
            hist_b[bucket_b]++;
        }

        for (int i = 0; i < 16; ++i) {
            if ((hist_a[i] == 0) != (hist_b[i] == 0)) {
                return 0;
            }
        }

        int sorted_a[16];
        int sorted_b[16];
        for (int i = 0; i < 16; ++i) {
            sorted_a[i] = hist_a[i];
            sorted_b[i] = hist_b[i];
        }

        for (int i = 1; i < 16; ++i) {
            int key_a = sorted_a[i];
            int key_b = sorted_b[i];
            int j = i - 1;

            while (j >= 0 && sorted_a[j] > key_a) {
                sorted_a[j + 1] = sorted_a[j];
                j--;
            }
            sorted_a[j + 1] = key_a;

            j = i - 1;
            while (j >= 0 && sorted_b[j] > key_b) {
                sorted_b[j + 1] = sorted_b[j];
                j--;
            }
            sorted_b[j + 1] = key_b;
        }

        for (int i = 0; i < 16; ++i) {
            int diff = sorted_a[i] - sorted_b[i];
            if (diff < 0) diff = -diff;
            if (diff > tolerance) {
                return 0;
            }
        }
    }

    return 1;
}
