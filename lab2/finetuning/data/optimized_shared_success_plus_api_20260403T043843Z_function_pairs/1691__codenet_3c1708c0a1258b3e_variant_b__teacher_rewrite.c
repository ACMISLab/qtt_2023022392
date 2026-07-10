/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1691
 * Dataset record id: teacher::codenet_3c1708c0a1258b3e_variant_b::grounded_direct_v1
 * sample_id: codenet_3c1708c0a1258b3e_variant_b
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
void analyze_matrix_alignment(const int *a, const int *b, int rows, int cols, int ret[3]) {
    ret[0] = 0;
    ret[1] = 0;
    ret[2] = 0;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; i++) {
        int row_base = i * cols;
        for (int j = 0; j < cols; j++) {
            int idx = row_base + j;
            int target = b[idx];

            if (a[idx] == target) {
                ret[0]++;
                continue;
            }

            int row_match = 0;
            for (int k = 0; k < cols; k++) {
                if (k == j) {
                    continue;
                }
                if (a[row_base + k] == target) {
                    row_match = 1;
                    break;
                }
            }

            if (row_match) {
                ret[1]++;
                continue;
            }

            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;

            int neighborhood_match = 0;
            for (int r = r0; r <= r1 && neighborhood_match == 0; r++) {
                int base = r * cols;
                for (int c = c0; c <= c1; c++) {
                    if (r == i && c == j) {
                        continue;
                    }
                    if (a[base + c] == target) {
                        neighborhood_match = 1;
                        break;
                    }
                }
            }

            if (neighborhood_match) {
                ret[2]++;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void analyze_matrix_alignment(const int *a, const int *b, int rows, int cols, int ret[3])
{
    ret[0] = 0;
    ret[1] = 0;
    ret[2] = 0;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int row_base = i * cols;
        const int *arow = a + row_base;
        const int *brow = b + row_base;

        for (int col = 0; col < cols; ++col) {
            int target = brow[col];
            int center = arow[col];

            if (center == target) {
                ret[0] += 1;
                continue;
            }

            int row_match = 0;
            for (int k = 0; k < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - k));
                vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(arow + k), vl);
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(va, target, vl);
                if (__riscv_vfirst_m_b32(meq, vl) >= 0) {
                    row_match = 1;
                    break;
                }
                k += (int)vl;
            }

            if (row_match) {
                ret[1] += 1;
                continue;
            }

            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            int c0 = (col > 0) ? (col - 1) : col;
            int c1 = (col + 1 < cols) ? (col + 1) : col;

            int neighborhood_match = 0;
            for (int r = r0; r <= r1 && neighborhood_match == 0; ++r) {
                const int *nrow = a + r * cols;
                for (int c = c0; c <= c1; ++c) {
                    if (nrow[c] == target) {
                        neighborhood_match = 1;
                        break;
                    }
                }
            }

            if (neighborhood_match) {
                ret[2] += 1;
            }
        }
    }
}
