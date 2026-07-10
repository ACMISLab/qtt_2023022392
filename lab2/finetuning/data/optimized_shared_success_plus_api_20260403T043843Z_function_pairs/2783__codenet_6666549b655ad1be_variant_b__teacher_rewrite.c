/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2783
 * Dataset record id: teacher::codenet_6666549b655ad1be_variant_b::grounded_direct_v1
 * sample_id: codenet_6666549b655ad1be_variant_b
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
int build_local_cooccurrence(const int *tokens, int token_count, int vocab_size, int radius, int *histogram, int *cooc_matrix) {
    int i, j, left, right, center, neighbor, row_offset;
    int distinct = 0;

    if (!tokens || !histogram || !cooc_matrix || token_count <= 0 || vocab_size <= 0) {
        return 0;
    }
    if (radius < 0) {
        radius = 0;
    }

    for (i = 0; i < vocab_size; ++i) {
        histogram[i] = 0;
        row_offset = i * vocab_size;
        for (j = 0; j < vocab_size; ++j) {
            cooc_matrix[row_offset + j] = 0;
        }
    }

    for (i = 0; i < token_count; ++i) {
        center = tokens[i];
        if (center < 0 || center >= vocab_size) {
            continue;
        }

        if (histogram[center] == 0) {
            distinct += 1;
        }
        histogram[center] += 1;

        left = i - radius;
        if (left < 0) {
            left = 0;
        }
        right = i + radius;
        if (right >= token_count) {
            right = token_count - 1;
        }

        row_offset = center * vocab_size;
        for (j = left; j <= right; ++j) {
            if (j == i) {
                continue;
            }
            neighbor = tokens[j];
            if (neighbor < 0 || neighbor >= vocab_size) {
                continue;
            }
            cooc_matrix[row_offset + neighbor] += 1;
        }
    }

    return distinct;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_local_cooccurrence(const int *tokens, int token_count, int vocab_size,
                             int radius, int *histogram, int *cooc_matrix)
{
    int distinct = 0;

    if (!tokens || !histogram || !cooc_matrix || token_count <= 0 || vocab_size <= 0) {
        return 0;
    }
    if (radius < 0) {
        radius = 0;
    }

    for (int i = 0; i < vocab_size; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(vocab_size - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(histogram + i), vz, vl);
        i += (int)vl;
    }

    size_t total = (size_t)vocab_size * (size_t)vocab_size;
    for (size_t idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e32m1(total - idx);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(cooc_matrix + idx), vz, vl);
        idx += vl;
    }

    for (int i = 0; i < token_count; ++i) {
        int center = tokens[i];
        if ((unsigned)center >= (unsigned)vocab_size) {
            continue;
        }

        if (histogram[center] == 0) {
            distinct += 1;
        }
        histogram[center] += 1;

        int left = i - radius;
        if (left < 0) {
            left = 0;
        }
        int right = i + radius;
        if (right >= token_count) {
            right = token_count - 1;
        }

        int row_offset = center * vocab_size;
        for (int j = left; j <= right; ++j) {
            if (j == i) {
                continue;
            }
            int neighbor = tokens[j];
            if ((unsigned)neighbor >= (unsigned)vocab_size) {
                continue;
            }
            cooc_matrix[row_offset + neighbor] += 1;
        }
    }

    return distinct;
}
