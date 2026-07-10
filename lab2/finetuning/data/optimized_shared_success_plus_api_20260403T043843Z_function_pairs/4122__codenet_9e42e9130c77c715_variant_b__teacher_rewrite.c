/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4122
 * Dataset record id: teacher::codenet_9e42e9130c77c715_variant_b::grounded_direct_v1
 * sample_id: codenet_9e42e9130c77c715_variant_b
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
long long compact_region_neighbor_sum(const int *matrix, unsigned int rows, unsigned int cols, unsigned int stride)
{
    unsigned int active_rows = rows;
    unsigned int active_cols = cols;

    while (active_rows > 0) {
        unsigned int j = 0;
        int nonzero_found = 0;
        while (j < cols) {
            if (matrix[(active_rows - 1) * stride + j] != 0) {
                nonzero_found = 1;
                break;
            }
            j++;
        }
        if (nonzero_found) {
            break;
        }
        active_rows--;
    }

    if (active_rows == 0) {
        return 0;
    }

    while (active_cols > 0) {
        unsigned int i = 0;
        int nonzero_found = 0;
        while (i < active_rows) {
            if (matrix[i * stride + (active_cols - 1)] != 0) {
                nonzero_found = 1;
                break;
            }
            i++;
        }
        if (nonzero_found) {
            break;
        }
        active_cols--;
    }

    if (active_cols == 0) {
        return 0;
    }

    long long total = 0;
    unsigned int i = 0;
    while (i < active_rows) {
        unsigned int j = 0;
        while (j < active_cols) {
            long long v = matrix[i * stride + j];
            if (i > 0) v += matrix[(i - 1) * stride + j];
            if (i + 1 < active_rows) v += matrix[(i + 1) * stride + j];
            if (j > 0) v += matrix[i * stride + (j - 1)];
            if (j + 1 < active_cols) v += matrix[i * stride + (j + 1)];
            total += v;
            j++;
        }
        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long compact_region_neighbor_sum(const int *matrix, unsigned int rows, unsigned int cols, unsigned int stride)
{
    unsigned int active_rows = rows;
    unsigned int active_cols = cols;

    while (active_rows > 0) {
        unsigned int j = 0;
        int nonzero_found = 0;
        while (j < cols) {
            if (matrix[(active_rows - 1) * stride + j] != 0) {
                nonzero_found = 1;
                break;
            }
            j++;
        }
        if (nonzero_found) {
            break;
        }
        active_rows--;
    }

    if (active_rows == 0) {
        return 0;
    }

    while (active_cols > 0) {
        unsigned int i = 0;
        int nonzero_found = 0;
        while (i < active_rows) {
            if (matrix[i * stride + (active_cols - 1)] != 0) {
                nonzero_found = 1;
                break;
            }
            i++;
        }
        if (nonzero_found) {
            break;
        }
        active_cols--;
    }

    if (active_cols == 0) {
        return 0;
    }

    long long total = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)active_cols);
    unsigned int i = 0;
    while (i < active_rows) {
        const int *row_ptr = matrix + (size_t)i * (size_t)stride;
        const int *up_ptr = (i > 0U) ? (row_ptr - (ptrdiff_t)stride) : 0;
        const int *down_ptr = (i + 1U < active_rows) ? (row_ptr + (ptrdiff_t)stride) : 0;

        size_t j = 0;
        size_t full = ((size_t)active_cols / vlmax) * vlmax;
        vint64m2_t vacc64 = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (j < full) {
            const int *p = row_ptr + j;
            size_t vl = vlmax;

            vint32m1_t vcur32 = __riscv_vle32_v_i32m1(p, vl);
            vint32m1_t vup32 = up_ptr ? __riscv_vle32_v_i32m1(up_ptr + j, vl) : __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vdown32 =
                down_ptr ? __riscv_vle32_v_i32m1(down_ptr + j, vl) : __riscv_vmv_v_x_i32m1(0, vl);

            int prev = (j == 0) ? 0 : p[-1];
            int next = (j + vl < (size_t)active_cols) ? p[vl] : 0;
            vint32m1_t vleft32 = __riscv_vslide1up_vx_i32m1(vcur32, prev, vl);
            vint32m1_t vright32 = __riscv_vslide1down_vx_i32m1(vcur32, next, vl);

            vint64m2_t vcur64 = __riscv_vwadd_vx_i64m2(vcur32, 0, vl);
            vint64m2_t vup64 = __riscv_vwadd_vx_i64m2(vup32, 0, vl);
            vint64m2_t vdown64 = __riscv_vwadd_vx_i64m2(vdown32, 0, vl);
            vint64m2_t vleft64 = __riscv_vwadd_vx_i64m2(vleft32, 0, vl);
            vint64m2_t vright64 = __riscv_vwadd_vx_i64m2(vright32, 0, vl);

            vint64m2_t vsum64 = __riscv_vadd_vv_i64m2(vcur64, vup64, vl);
            vsum64 = __riscv_vadd_vv_i64m2(vsum64, vdown64, vl);
            vsum64 = __riscv_vadd_vv_i64m2(vsum64, vleft64, vl);
            vsum64 = __riscv_vadd_vv_i64m2(vsum64, vright64, vl);

            vacc64 = __riscv_vadd_vv_i64m2(vacc64, vsum64, vl);
            j += vl;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vrow = __riscv_vredsum_vs_i64m2_i64m1(vacc64, vzero, vlmax);
        total += (long long)__riscv_vmv_x_s_i64m1_i64(vrow);

        while (j < (size_t)active_cols) {
            long long v = row_ptr[j];
            if (i > 0U) {
                v += (long long)up_ptr[j];
            }
            if (i + 1U < active_rows) {
                v += (long long)down_ptr[j];
            }
            if (j > 0) {
                v += (long long)row_ptr[j - 1];
            }
            if (j + 1U < (size_t)active_cols) {
                v += (long long)row_ptr[j + 1];
            }
            total += v;
            j++;
        }

        i++;
    }

    return total;
}
