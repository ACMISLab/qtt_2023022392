/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6495
 * Dataset record id: teacher::codenet_19778a529035ee02_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_19778a529035ee02_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void matrix_local_kmin_mean(const float *matrix, float *out, int rows, int cols, int k) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            float sorted_vals[9];
            int n = 0;
            int dr = -1;
            while (dr <= 1) {
                int rr = r + dr;
                if (rr >= 0 && rr < rows) {
                    int dc = -1;
                    while (dc <= 1) {
                        int cc = c + dc;
                        if (cc >= 0 && cc < cols) {
                            float key = matrix[rr * cols + cc];
                            int left = 0;
                            int right = n;
                            while (left < right) {
                                int mid = left + (right - left) / 2;
                                if (sorted_vals[mid] <= key) {
                                    left = mid + 1;
                                } else {
                                    right = mid;
                                }
                            }
                            int j = n - 1;
                            while (j >= left) {
                                sorted_vals[j + 1] = sorted_vals[j];
                                j--;
                            }
                            sorted_vals[left] = key;
                            n++;
                        }
                        dc++;
                    }
                }
                dr++;
            }

            if (k < 1) {
                out[r * cols + c] = sorted_vals[0];
            } else {
                int use = k;
                if (use > n) {
                    use = n;
                }
                float sum = 0.0f;
                int i = 0;
                while (i < use) {
                    sum += sorted_vals[i];
                    i++;
                }
                out[r * cols + c] = sum / (float)use;
            }
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_local_kmin_mean(const float *matrix, float *out, int rows, int cols, int k)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r + 1 < rows && c > 0 && c + 1 < cols) {
                continue;
            }

            float sorted_vals[9];
            int n = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr >= 0 && rr < rows) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc >= 0 && cc < cols) {
                            float key = matrix[rr * cols + cc];
                            int left = 0;
                            int right = n;
                            while (left < right) {
                                int mid = left + (right - left) / 2;
                                if (sorted_vals[mid] <= key) {
                                    left = mid + 1;
                                } else {
                                    right = mid;
                                }
                            }
                            for (int j = n - 1; j >= left; --j) {
                                sorted_vals[j + 1] = sorted_vals[j];
                            }
                            sorted_vals[left] = key;
                            ++n;
                        }
                    }
                }
            }

            if (k < 1) {
                out[row_base + c] = sorted_vals[0];
            } else {
                int use = k;
                if (use > n) {
                    use = n;
                }
                float sum = 0.0f;
                for (int i = 0; i < use; ++i) {
                    sum += sorted_vals[i];
                }
                out[row_base + c] = sum / (float)use;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    int use = k;
    if (use < 1) {
        use = 1;
    }
    if (use > 9) {
        use = 9;
    }

    for (int r = 1; r + 1 < rows; ++r) {
        int row_base = r * cols;
        const float *rowm1 = matrix + (r - 1) * cols;
        const float *row0 = matrix + r * cols;
        const float *rowp1 = matrix + (r + 1) * cols;

        int c = 1;
        while (c + 1 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vfloat32m1_t a0 = __riscv_vle32_v_f32m1(rowm1 + c - 1, vl);
            vfloat32m1_t a1 = __riscv_vle32_v_f32m1(rowm1 + c, vl);
            vfloat32m1_t a2 = __riscv_vle32_v_f32m1(rowm1 + c + 1, vl);
            vfloat32m1_t a3 = __riscv_vle32_v_f32m1(row0 + c - 1, vl);
            vfloat32m1_t a4 = __riscv_vle32_v_f32m1(row0 + c, vl);
            vfloat32m1_t a5 = __riscv_vle32_v_f32m1(row0 + c + 1, vl);
            vfloat32m1_t a6 = __riscv_vle32_v_f32m1(rowp1 + c - 1, vl);
            vfloat32m1_t a7 = __riscv_vle32_v_f32m1(rowp1 + c, vl);
            vfloat32m1_t a8 = __riscv_vle32_v_f32m1(rowp1 + c + 1, vl);

#define CSWAP(a, b)                                                                                 \
    do {                                                                                             \
        vbool32_t m = __riscv_vmflt_vv_f32m1_b32((b), (a), vl);                                      \
        vfloat32m1_t na = __riscv_vmerge_vvm_f32m1((a), (b), m, vl);                                  \
        vfloat32m1_t nb = __riscv_vmerge_vvm_f32m1((b), (a), m, vl);                                  \
        (a) = na;                                                                                    \
        (b) = nb;                                                                                    \
    } while (0)

            for (int pass = 0; pass < 9; ++pass) {
                if ((pass & 1) == 0) {
                    CSWAP(a0, a1);
                    CSWAP(a2, a3);
                    CSWAP(a4, a5);
                    CSWAP(a6, a7);
                } else {
                    CSWAP(a1, a2);
                    CSWAP(a3, a4);
                    CSWAP(a5, a6);
                    CSWAP(a7, a8);
                }
            }

#undef CSWAP

            vfloat32m1_t vsum = a0;
            if (use > 1) {
                vsum = __riscv_vfadd_vv_f32m1(vsum, a1, vl);
            }
            if (use > 2) {
                vsum = __riscv_vfadd_vv_f32m1(vsum, a2, vl);
            }
            if (use > 3) {
                vsum = __riscv_vfadd_vv_f32m1(vsum, a3, vl);
            }
            if (use > 4) {
                vsum = __riscv_vfadd_vv_f32m1(vsum, a4, vl);
            }
            if (use > 5) {
                vsum = __riscv_vfadd_vv_f32m1(vsum, a5, vl);
            }
            if (use > 6) {
                vsum = __riscv_vfadd_vv_f32m1(vsum, a6, vl);
            }
            if (use > 7) {
                vsum = __riscv_vfadd_vv_f32m1(vsum, a7, vl);
            }
            if (use > 8) {
                vsum = __riscv_vfadd_vv_f32m1(vsum, a8, vl);
            }

            vfloat32m1_t vout = __riscv_vfdiv_vf_f32m1(vsum, (float)use, vl);
            __riscv_vse32_v_f32m1(out + row_base + c, vout, vl);

            c += (int)vl;
        }
    }
}
