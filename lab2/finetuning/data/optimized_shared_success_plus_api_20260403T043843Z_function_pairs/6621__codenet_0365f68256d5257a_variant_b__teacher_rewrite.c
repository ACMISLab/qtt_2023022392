/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6621
 * Dataset record id: teacher::codenet_0365f68256d5257a_variant_b::grounded_direct_v1
 * sample_id: codenet_0365f68256d5257a_variant_b
 * split: val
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
int compute_rotated_row_neighborhood(const int *matrix, int rows, int cols, int *row_flags, int *out_scores) {
    if (!matrix || !row_flags || !out_scores || rows <= 0 || cols <= 0) {
        return -1;
    }

    int valid_rows = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix + r * cols;
        int drops = 0;

        for (int c = 1; c < cols; ++c) {
            if (row[c - 1] > row[c]) {
                ++drops;
                if (drops > 1) {
                    break;
                }
            }
        }

        int ok = 1;
        if (drops > 1) {
            ok = 0;
        } else if (drops == 1 && row[0] < row[cols - 1]) {
            ok = 0;
        }

        row_flags[r] = ok;
        if (ok) {
            ++valid_rows;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int up_base = (r > 0) ? (r - 1) * cols : row_base;
        int down_base = (r + 1 < rows) ? (r + 1) * cols : row_base;

        for (int c = 0; c < cols; ++c) {
            int left_c = (c == 0) ? (cols - 1) : (c - 1);
            int right_c = (c + 1 == cols) ? 0 : (c + 1);

            int center = matrix[row_base + c];
            int cross = center
                      + matrix[row_base + left_c]
                      + matrix[row_base + right_c]
                      + matrix[up_base + c]
                      + matrix[down_base + c];

            int diag = 0;
            if (r > 0 && c > 0) {
                diag += matrix[(r - 1) * cols + (c - 1)];
            }
            if (r + 1 < rows && c + 1 < cols) {
                diag += matrix[(r + 1) * cols + (c + 1)];
            }

            int weight = row_flags[r] ? 2 : -1;
            if (r > 0 && row_flags[r - 1]) {
                ++weight;
            }
            if (r + 1 < rows && row_flags[r + 1]) {
                ++weight;
            }

            out_scores[row_base + c] = (cross + diag) * weight;
        }
    }

    return valid_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_rotated_row_neighborhood(const int *matrix, int rows, int cols, int *row_flags, int *out_scores)
{
    if (!matrix || !row_flags || !out_scores || rows <= 0 || cols <= 0) {
        return -1;
    }

    int valid_rows = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix + r * cols;
        int drops = 0;

        for (int c = 1; c < cols; ++c) {
            if (row[c - 1] > row[c]) {
                ++drops;
                if (drops > 1) {
                    break;
                }
            }
        }

        int ok = 1;
        if (drops > 1) {
            ok = 0;
        } else if (drops == 1 && row[0] < row[cols - 1]) {
            ok = 0;
        }

        row_flags[r] = ok;
        if (ok) {
            ++valid_rows;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int up_base = (r > 0) ? (r - 1) * cols : row_base;
        int down_base = (r + 1 < rows) ? (r + 1) * cols : row_base;
        const int *rowp = matrix + row_base;
        const int *upp = matrix + up_base;
        const int *downp = matrix + down_base;
        int *outp = out_scores + row_base;

        int weight = row_flags[r] ? 2 : -1;
        if (r > 0 && row_flags[r - 1]) {
            ++weight;
        }
        if (r + 1 < rows && row_flags[r + 1]) {
            ++weight;
        }

        if (cols == 1) {
            int center = rowp[0];
            int cross = center + center + center + upp[0] + downp[0];
            outp[0] = cross * weight;
            continue;
        }

        {
            int c = 0;
            int left_c = cols - 1;
            int right_c = 1;
            int center = rowp[c];
            int cross = center
                      + rowp[left_c]
                      + rowp[right_c]
                      + upp[c]
                      + downp[c];

            int diag = 0;
            if (r + 1 < rows) {
                diag += downp[1];
            }

            outp[c] = (cross + diag) * weight;
        }

        int c = 1;
        if (r > 0) {
            if (r + 1 < rows) {
                while (c < cols - 1) {
                    size_t rem = (size_t)((cols - 1) - c);
                    size_t vl = rem > vlmax ? vlmax : rem;

                    vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c), vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c - 1), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c + 1), vl);
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(upp + c), vl);
                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(downp + c), vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vleft, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);

                    vint32m1_t vdiag_up = __riscv_vle32_v_i32m1((const int32_t *)(upp + c - 1), vl);
                    vint32m1_t vdiag_down = __riscv_vle32_v_i32m1((const int32_t *)(downp + c + 1), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdiag_up, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdiag_down, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(outp + c), __riscv_vmul_vx_i32m1(vsum, weight, vl), vl);
                    c += (int)vl;
                }
            } else {
                while (c < cols - 1) {
                    size_t rem = (size_t)((cols - 1) - c);
                    size_t vl = rem > vlmax ? vlmax : rem;

                    vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c), vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c - 1), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c + 1), vl);
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(upp + c), vl);
                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(downp + c), vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vleft, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);

                    vint32m1_t vdiag_up = __riscv_vle32_v_i32m1((const int32_t *)(upp + c - 1), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdiag_up, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(outp + c), __riscv_vmul_vx_i32m1(vsum, weight, vl), vl);
                    c += (int)vl;
                }
            }
        } else {
            if (r + 1 < rows) {
                while (c < cols - 1) {
                    size_t rem = (size_t)((cols - 1) - c);
                    size_t vl = rem > vlmax ? vlmax : rem;

                    vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c), vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c - 1), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c + 1), vl);
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(upp + c), vl);
                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(downp + c), vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vleft, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);

                    vint32m1_t vdiag_down = __riscv_vle32_v_i32m1((const int32_t *)(downp + c + 1), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdiag_down, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(outp + c), __riscv_vmul_vx_i32m1(vsum, weight, vl), vl);
                    c += (int)vl;
                }
            } else {
                while (c < cols - 1) {
                    size_t rem = (size_t)((cols - 1) - c);
                    size_t vl = rem > vlmax ? vlmax : rem;

                    vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c), vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c - 1), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c + 1), vl);
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(upp + c), vl);
                    vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(downp + c), vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vleft, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(outp + c), __riscv_vmul_vx_i32m1(vsum, weight, vl), vl);
                    c += (int)vl;
                }
            }
        }

        {
            int cc = cols - 1;
            int left_c = cc - 1;
            int right_c = 0;

            int center = rowp[cc];
            int cross = center
                      + rowp[left_c]
                      + rowp[right_c]
                      + upp[cc]
                      + downp[cc];

            int diag = 0;
            if (r > 0) {
                diag += upp[cc - 1];
            }

            outp[cc] = (cross + diag) * weight;
        }
    }

    return valid_rows;
}
