/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0300
 * Dataset record id: teacher::codenet_00c165773589d575_variant_b::grounded_direct_v1
 * sample_id: codenet_00c165773589d575_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int find_monotone_partition_tile(const int *matrix, int rows, int cols, int stride) {
    if (matrix == 0 || rows < 4 || cols < 4 || stride < cols) {
        return 0;
    }

    int features[10];
    int group_a[10];
    int group_b[10];

    for (int r = 0; r <= rows - 4; ++r) {
        for (int c = 0; c <= cols - 4; ++c) {
            int n = 0;
            for (int br = 0; br < 3; ++br) {
                for (int bc = 0; bc < 3; ++bc) {
                    int base = (r + br) * stride + (c + bc);
                    features[n++] = matrix[base] + matrix[base + 1] +
                                    matrix[base + stride] + matrix[base + stride + 1];
                }
            }
            features[n++] = matrix[r * stride + c] +
                            matrix[(r + 3) * stride + (c + 3)] -
                            matrix[r * stride + (c + 3)] -
                            matrix[(r + 3) * stride + c];

            for (int mask = 1; mask < (1 << 10) - 1; ++mask) {
                int ac = 0;
                int bc = 0;

                for (int k = 0; k < 10; ++k) {
                    if (mask & (1 << k)) {
                        group_a[ac++] = features[k];
                    } else {
                        group_b[bc++] = features[k];
                    }
                }

                int ordered = 1;
                for (int k = 1; k < ac; ++k) {
                    if (group_a[k] < group_a[k - 1]) {
                        ordered = 0;
                        break;
                    }
                }
                if (!ordered) {
                    continue;
                }

                for (int k = 1; k < bc; ++k) {
                    if (group_b[k] < group_b[k - 1]) {
                        ordered = 0;
                        break;
                    }
                }

                if (ordered) {
                    return 1;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_monotone_partition_tile(const int *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows < 4 || cols < 4 || stride < cols) {
        return 0;
    }

    int features[10];
    int group_a[10];
    int group_b[10];
    const ptrdiff_t byte_step = (ptrdiff_t)sizeof(int);

    for (int r = 0; r <= rows - 4; ++r) {
        for (int c = 0; c <= cols - 4; ++c) {
            int n = 0;

            for (int br = 0; br < 3; ++br) {
                const int *row0 = matrix + (r + br) * stride + c;
                const int *row1 = row0 + stride;
                int bc_idx = 0;

                while (bc_idx < 3) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(3 - bc_idx));
                    vint32m1_t v00 = __riscv_vlse32_v_i32m1(row0 + bc_idx, byte_step, vl);
                    vint32m1_t v01 = __riscv_vlse32_v_i32m1(row0 + bc_idx + 1, byte_step, vl);
                    vint32m1_t v10 = __riscv_vlse32_v_i32m1(row1 + bc_idx, byte_step, vl);
                    vint32m1_t v11 = __riscv_vlse32_v_i32m1(row1 + bc_idx + 1, byte_step, vl);

                    vint32m1_t s0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
                    vint32m1_t s1 = __riscv_vadd_vv_i32m1(v10, v11, vl);
                    vint32m1_t sum = __riscv_vadd_vv_i32m1(s0, s1, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(features + n), sum, vl);
                    n += (int)vl;

                    bc_idx += (int)vl;
                }
            }

            features[n++] = matrix[r * stride + c] +
                            matrix[(r + 3) * stride + (c + 3)] -
                            matrix[r * stride + (c + 3)] -
                            matrix[(r + 3) * stride + c];

            for (int mask = 1; mask < (1 << 10) - 1; ++mask) {
                int ac = 0;
                int bc = 0;

                for (int k = 0; k < 10; ++k) {
                    if (mask & (1 << k)) {
                        group_a[ac++] = features[k];
                    } else {
                        group_b[bc++] = features[k];
                    }
                }

                int ordered = 1;
                for (int k = 1; k < ac; ++k) {
                    if (group_a[k] < group_a[k - 1]) {
                        ordered = 0;
                        break;
                    }
                }
                if (!ordered) {
                    continue;
                }

                for (int k = 1; k < bc; ++k) {
                    if (group_b[k] < group_b[k - 1]) {
                        ordered = 0;
                        break;
                    }
                }

                if (ordered) {
                    return 1;
                }
            }
        }
    }

    return 0;
}
