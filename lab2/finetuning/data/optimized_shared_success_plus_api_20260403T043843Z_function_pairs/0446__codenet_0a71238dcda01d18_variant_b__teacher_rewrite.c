/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0446
 * Dataset record id: teacher::codenet_0a71238dcda01d18_variant_b::grounded_direct_v1
 * sample_id: codenet_0a71238dcda01d18_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int collect_leftward_anchor_scores(const int *matrix, int rows, int cols, int *anchors, int *scores) {
    if (matrix == 0 || anchors == 0 || scores == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int c = cols - 1;

        while (c > 0 && matrix[base + c - 1] <= matrix[base + c]) {
            c--;
        }

        anchors[r] = c;

        int sum = matrix[base + c];
        if (r > 0) {
            sum += matrix[(r - 1) * cols + c];
        }
        if (r + 1 < rows) {
            sum += matrix[(r + 1) * cols + c];
        }
        if (c > 0) {
            sum += matrix[base + c - 1];
        }
        if (c + 1 < cols) {
            sum += matrix[base + c + 1];
        }

        scores[r] = sum;
        r++;
    }

    return rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_leftward_anchor_scores(const int *matrix, int rows, int cols, int *anchors, int *scores)
{
    if (matrix == 0 || anchors == 0 || scores == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int c = cols - 1;
        if (c > 0 && cols >= 4) {
            int end = c;
            while (end > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)end);
                const int *curr_ptr = matrix + base + end;
                const int *prev_ptr = curr_ptr - 1;
                ptrdiff_t step = -(ptrdiff_t)sizeof(int);

                vint32m1_t vcurr = __riscv_vlse32_v_i32m1(curr_ptr, step, vl);
                vint32m1_t vprev = __riscv_vlse32_v_i32m1(prev_ptr, step, vl);

                vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(vprev, vcurr, vl);
                if (__riscv_vcpop_m_b32(m, vl) != 0) {
                    long first = __riscv_vfirst_m_b32(m, vl);
                    c = end - (int)first;
                    break;
                }

                end -= (int)vl;
                if (end == 0) {
                    c = 0;
                    break;
                }
            }
        } else {
            while (c > 0 && matrix[base + c - 1] <= matrix[base + c]) {
                c--;
            }
        }

        anchors[r] = c;

        int sum = matrix[base + c];
        if (r > 0) {
            sum += matrix[(r - 1) * cols + c];
        }
        if (r + 1 < rows) {
            sum += matrix[(r + 1) * cols + c];
        }
        if (c > 0) {
            sum += matrix[base + c - 1];
        }
        if (c + 1 < cols) {
            sum += matrix[base + c + 1];
        }

        scores[r] = sum;
    }

    return rows;
}
