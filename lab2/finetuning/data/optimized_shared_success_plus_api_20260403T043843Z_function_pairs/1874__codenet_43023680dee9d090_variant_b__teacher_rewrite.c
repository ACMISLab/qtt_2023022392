/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1874
 * Dataset record id: teacher::codenet_43023680dee9d090_variant_b::grounded_direct_v1
 * sample_id: codenet_43023680dee9d090_variant_b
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
int compact_adjacent_equal_rows(int *matrix, int rows, int cols)
{
    if (!matrix || rows <= 0 || cols <= 0) {
        return 0;
    }

    int r = 0;
    while (r < rows - 1) {
        int c = 0;
        while (c < cols && matrix[r * cols + c] == matrix[(r + 1) * cols + c]) {
            c++;
        }

        if (c == cols) {
            int src = r + 1;
            while (src < rows - 1) {
                int cc = 0;
                while (cc < cols) {
                    matrix[src * cols + cc] = matrix[(src + 1) * cols + cc];
                    cc++;
                }
                src++;
            }
            rows--;
        } else {
            r++;
        }
    }

    return rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_adjacent_equal_rows(int *matrix, int rows, int cols)
{
    if (!matrix || rows <= 0 || cols <= 0) {
        return 0;
    }

    int r = 0;
    while (r < rows - 1) {
        int equal = 1;
        int c = 0;
        int *row0 = matrix + (ptrdiff_t)r * cols;
        int *row1 = matrix + (ptrdiff_t)(r + 1) * cols;

        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v0 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1(row1 + c, vl);
            vbool32_t neq = __riscv_vmsne_vv_i32m1_b32(v0, v1, vl);
            long pos = __riscv_vfirst_m_b32(neq, vl);
            if (pos >= 0) {
                equal = 0;
                break;
            }
            c += (int)vl;
        }

        if (equal) {
            int src = r + 1;
            while (src < rows - 1) {
                int *dst_row = matrix + (ptrdiff_t)src * cols;
                int *src_row = matrix + (ptrdiff_t)(src + 1) * cols;
                int cc = 0;
                while (cc < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - cc));
                    vint32m1_t v = __riscv_vle32_v_i32m1(src_row + cc, vl);
                    __riscv_vse32_v_i32m1(dst_row + cc, v, vl);
                    cc += (int)vl;
                }
                src++;
            }
            rows--;
        } else {
            r++;
        }
    }

    return rows;
}
