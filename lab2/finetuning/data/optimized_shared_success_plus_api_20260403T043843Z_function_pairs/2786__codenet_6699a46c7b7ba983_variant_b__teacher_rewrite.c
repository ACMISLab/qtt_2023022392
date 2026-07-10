/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2786
 * Dataset record id: teacher::codenet_6699a46c7b7ba983_variant_b::grounded_direct_v1
 * sample_id: codenet_6699a46c7b7ba983_variant_b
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
int build_block_histogram_2d(const int *matrix, int rows, int cols,
                             int block_h, int block_w,
                             int *unique_values, int *counts, int max_unique) {
    if (!matrix || !unique_values || !counts ||
        rows <= 0 || cols <= 0 ||
        block_h <= 0 || block_w <= 0 ||
        max_unique <= 0) {
        return 0;
    }

    int used = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = matrix + r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int v = row_ptr[c];
                    int found = -1;

                    for (int i = 0; i < used; ++i) {
                        if (unique_values[i] == v) {
                            found = i;
                            break;
                        }
                    }

                    if (found >= 0) {
                        counts[found] += 1;
                    } else if (used < max_unique) {
                        unique_values[used] = v;
                        counts[used] = 1;
                        used += 1;
                    }
                }
            }
        }
    }

    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_block_histogram_2d(const int *matrix, int rows, int cols, int block_h, int block_w, int *unique_values, int *counts, int max_unique)
{
    if (!matrix || !unique_values || !counts ||
        rows <= 0 || cols <= 0 ||
        block_h <= 0 || block_w <= 0 ||
        max_unique <= 0) {
        return 0;
    }

    int used = 0;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = matrix + r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int v = row_ptr[c];
                    int found = -1;

                    int i = 0;
                    while (i < used) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(used - i));
                        vint32m1_t vu = __riscv_vle32_v_i32m1((const int32_t *)(unique_values + i), vl);
                        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vu, v, vl);
                        long pos = __riscv_vfirst_m_b32(meq, vl);
                        if (pos >= 0) {
                            found = i + (int)pos;
                            break;
                        }
                        i += (int)vl;
                    }

                    if (found >= 0) {
                        counts[found] += 1;
                    } else if (used < max_unique) {
                        unique_values[used] = v;
                        counts[used] = 1;
                        used += 1;
                    }
                }
            }
        }
    }

    return used;
}
