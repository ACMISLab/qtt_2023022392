/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1502
 * Dataset record id: teacher::codenet_35c0e83e58bffcf2_variant_b::grounded_direct_v1
 * sample_id: codenet_35c0e83e58bffcf2_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int partition_matrix_rows_by_band_neighborhood(int *matrix, int rows, int cols, int left, int right, int band_col, int band_width) {
    if (!matrix || rows <= 0 || cols <= 0 || left < 0 || right >= rows || left > right || band_width <= 0) {
        return -1;
    }
    if (band_col < 0) {
        band_col = 0;
    }
    if (band_col >= cols) {
        return -1;
    }

    int band_end = band_col + band_width;
    if (band_end > cols) {
        band_end = cols;
    }

    int i = left;
    int j = right;
    long long pivot_score = 0;

    int r = left - 1;
    while (r <= left + 1) {
        if (r >= 0 && r < rows) {
            int c = band_col;
            while (c < band_end) {
                pivot_score += matrix[r * cols + c];
                c++;
            }
        }
        r++;
    }

    while (i <= j) {
        long long score_i = 0;
        r = i - 1;
        while (r <= i + 1) {
            if (r >= 0 && r < rows) {
                int c = band_col;
                while (c < band_end) {
                    score_i += matrix[r * cols + c];
                    c++;
                }
            }
            r++;
        }

        while (i <= right && score_i < pivot_score) {
            i++;
            if (i > right) {
                break;
            }
            score_i = 0;
            r = i - 1;
            while (r <= i + 1) {
                if (r >= 0 && r < rows) {
                    int c = band_col;
                    while (c < band_end) {
                        score_i += matrix[r * cols + c];
                        c++;
                    }
                }
                r++;
            }
        }

        long long score_j = 0;
        r = j - 1;
        while (r <= j + 1) {
            if (r >= 0 && r < rows) {
                int c = band_col;
                while (c < band_end) {
                    score_j += matrix[r * cols + c];
                    c++;
                }
            }
            r++;
        }

        while (j >= left && score_j > pivot_score) {
            j--;
            if (j < left) {
                break;
            }
            score_j = 0;
            r = j - 1;
            while (r <= j + 1) {
                if (r >= 0 && r < rows) {
                    int c = band_col;
                    while (c < band_end) {
                        score_j += matrix[r * cols + c];
                        c++;
                    }
                }
                r++;
            }
        }

        if (i <= j) {
            int c = 0;
            while (c < cols) {
                int tmp = matrix[i * cols + c];
                matrix[i * cols + c] = matrix[j * cols + c];
                matrix[j * cols + c] = tmp;
                c++;
            }
            i++;
            j--;
        }
    }

    return i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_matrix_rows_by_band_neighborhood(int *matrix, int rows, int cols, int left, int right, int band_col, int band_width)
{
    if (!matrix || rows <= 0 || cols <= 0 || left < 0 || right >= rows || left > right || band_width <= 0) {
        return -1;
    }
    if (band_col < 0) {
        band_col = 0;
    }
    if (band_col >= cols) {
        return -1;
    }

    int band_end = band_col + band_width;
    if (band_end > cols) {
        band_end = cols;
    }

    int i = left;
    int j = right;
    long long pivot_score = 0;

    int r = left - 1;
    while (r <= left + 1) {
        if (r >= 0 && r < rows) {
            int c = band_col;
            while (c < band_end) {
                pivot_score += matrix[r * cols + c];
                c++;
            }
        }
        r++;
    }

    while (i <= j) {
        long long score_i = 0;
        r = i - 1;
        while (r <= i + 1) {
            if (r >= 0 && r < rows) {
                int c = band_col;
                while (c < band_end) {
                    score_i += matrix[r * cols + c];
                    c++;
                }
            }
            r++;
        }

        while (i <= right && score_i < pivot_score) {
            i++;
            if (i > right) {
                break;
            }
            score_i = 0;
            r = i - 1;
            while (r <= i + 1) {
                if (r >= 0 && r < rows) {
                    int c = band_col;
                    while (c < band_end) {
                        score_i += matrix[r * cols + c];
                        c++;
                    }
                }
                r++;
            }
        }

        long long score_j = 0;
        r = j - 1;
        while (r <= j + 1) {
            if (r >= 0 && r < rows) {
                int c = band_col;
                while (c < band_end) {
                    score_j += matrix[r * cols + c];
                    c++;
                }
            }
            r++;
        }

        while (j >= left && score_j > pivot_score) {
            j--;
            if (j < left) {
                break;
            }
            score_j = 0;
            r = j - 1;
            while (r <= j + 1) {
                if (r >= 0 && r < rows) {
                    int c = band_col;
                    while (c < band_end) {
                        score_j += matrix[r * cols + c];
                        c++;
                    }
                }
                r++;
            }
        }

        if (i <= j) {
            int base_off_i = i * cols;
            int base_off_j = j * cols;

            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m2((size_t)(cols - c));
                int32_t *pi = (int32_t *)(matrix + base_off_i + c);
                int32_t *pj = (int32_t *)(matrix + base_off_j + c);

                vint32m2_t vi = __riscv_vle32_v_i32m2((const int32_t *)pi, vl);
                vint32m2_t vj = __riscv_vle32_v_i32m2((const int32_t *)pj, vl);

                __riscv_vse32_v_i32m2(pi, vj, vl);
                __riscv_vse32_v_i32m2(pj, vi, vl);

                c += (int)vl;
            }

            i++;
            j--;
        }
    }

    return i;
}
