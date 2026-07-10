/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0497
 * Dataset record id: teacher::codenet_0e7ec366e9fd3437_variant_b::grounded_direct_v1
 * sample_id: codenet_0e7ec366e9fd3437_variant_b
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
void build_neighbor_accum_matrix(const int *a, const int *b, int row_count, int col_count, int *base, int *accum) {
    if (!a || !b || !base || !accum || row_count <= 0 || col_count <= 0) {
        return;
    }

    for (int i = 0; i < row_count; ++i) {
        int row_offset = i * col_count;
        int ai = a[i];
        for (int j = 0; j < col_count; ++j) {
            int bj = b[j];
            int diff = ai - bj;
            base[row_offset + j] = ai * bj + diff * diff;
        }
    }

    for (int i = 0; i < row_count; ++i) {
        int row_offset = i * col_count;
        for (int j = 0; j < col_count; ++j) {
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < row_count) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < col_count) ? (j + 1) : j;

            int sum = 0;
            for (int r = r0; r <= r1; ++r) {
                int nrow = r * col_count;
                for (int c = c0; c <= c1; ++c) {
                    sum += base[nrow + c];
                }
            }
            accum[row_offset + j] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_neighbor_accum_matrix(const int *a, const int *b, int row_count, int col_count, int *base, int *accum)
{
    if (!a || !b || !base || !accum || row_count <= 0 || col_count <= 0) {
        return;
    }

    size_t rows = (size_t)row_count;
    size_t cols = (size_t)col_count;
    bool overflow = false;
    size_t mat_elems = rows * cols;
    if (rows != 0 && mat_elems / rows != cols) {
        overflow = true;
    }

    size_t mat_bytes = mat_elems * sizeof(int);
    if (!overflow && mat_elems != 0 && mat_bytes / mat_elems != sizeof(int)) {
        overflow = true;
    }

    const char *a0 = (const char *)a;
    const char *b0 = (const char *)b;
    const char *base0 = (const char *)base;
    const char *accum0 = (const char *)accum;

    const char *a1 = a0 + rows * sizeof(int);
    const char *b1 = b0 + cols * sizeof(int);
    const char *base1 = base0 + mat_bytes;
    const char *accum1 = accum0 + mat_bytes;

    bool alias = overflow;
    if (!alias) {
        if ((base0 < a1) && (a0 < base1)) {
            alias = true;
        } else if ((base0 < b1) && (b0 < base1)) {
            alias = true;
        } else if ((accum0 < a1) && (a0 < accum1)) {
            alias = true;
        } else if ((accum0 < b1) && (b0 < accum1)) {
            alias = true;
        } else if ((base0 < accum1) && (accum0 < base1)) {
            alias = true;
        }
    }

    if (alias) {
        for (int i = 0; i < row_count; ++i) {
            int row_offset = i * col_count;
            int ai = a[i];
            for (int j = 0; j < col_count; ++j) {
                int bj = b[j];
                int diff = ai - bj;
                base[row_offset + j] = ai * bj + diff * diff;
            }
        }

        for (int i = 0; i < row_count; ++i) {
            int row_offset = i * col_count;
            for (int j = 0; j < col_count; ++j) {
                int r0 = (i > 0) ? (i - 1) : i;
                int r1 = (i + 1 < row_count) ? (i + 1) : i;
                int c0 = (j > 0) ? (j - 1) : j;
                int c1 = (j + 1 < col_count) ? (j + 1) : j;

                int sum = 0;
                for (int r = r0; r <= r1; ++r) {
                    int nrow = r * col_count;
                    for (int c = c0; c <= c1; ++c) {
                        sum += base[nrow + c];
                    }
                }
                accum[row_offset + j] = sum;
            }
        }
        return;
    }

    for (int i = 0; i < row_count; ++i) {
        int row_offset = i * col_count;
        int ai = a[i];
        int j = 0;
        while (j < col_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(col_count - j));

            vint32m1_t vb = __riscv_vle32_v_i32m1(b + j, vl);
            vint32m1_t vai = __riscv_vmv_v_x_i32m1(ai, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vai, vb, vl);

            vint32m1_t vprod = __riscv_vmul_vx_i32m1(vb, ai, vl);
            vint32m1_t vsq = __riscv_vmul_vv_i32m1(vdiff, vdiff, vl);
            vint32m1_t vres = __riscv_vadd_vv_i32m1(vprod, vsq, vl);

            __riscv_vse32_v_i32m1(base + row_offset + j, vres, vl);
            j += (int)vl;
        }
    }

    for (int i = 0; i < row_count; ++i) {
        int row_offset = i * col_count;
        int r0 = (i > 0) ? (i - 1) : i;
        int r1 = (i + 1 < row_count) ? (i + 1) : i;

        {
            int j = 0;
            int c0 = j;
            int c1 = (j + 1 < col_count) ? (j + 1) : j;
            int sum = 0;
            for (int r = r0; r <= r1; ++r) {
                int nrow = r * col_count;
                for (int c = c0; c <= c1; ++c) {
                    sum += base[nrow + c];
                }
            }
            accum[row_offset + j] = sum;
        }

        if (col_count > 2) {
            const int *row_up = (i > 0) ? (base + (i - 1) * col_count) : 0;
            const int *row_mid = base + i * col_count;
            const int *row_dn = (i + 1 < row_count) ? (base + (i + 1) * col_count) : 0;

            int j = 1;
            int interior_end = col_count - 1;
            while (j < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - j));
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                if (row_up) {
                    vint32m1_t v0 = __riscv_vle32_v_i32m1(row_up + j - 1, vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1(row_up + j, vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1(row_up + j + 1, vl);
                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, v2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                }

                {
                    vint32m1_t v0 = __riscv_vle32_v_i32m1(row_mid + j - 1, vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1(row_mid + j, vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1(row_mid + j + 1, vl);
                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, v2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                }

                if (row_dn) {
                    vint32m1_t v0 = __riscv_vle32_v_i32m1(row_dn + j - 1, vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1(row_dn + j, vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1(row_dn + j + 1, vl);
                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, v2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                }

                __riscv_vse32_v_i32m1(accum + row_offset + j, vsum, vl);
                j += (int)vl;
            }
        }

        if (col_count > 1) {
            int j = col_count - 1;
            int c0 = j - 1;
            int c1 = j;
            int sum = 0;
            for (int r = r0; r <= r1; ++r) {
                int nrow = r * col_count;
                for (int c = c0; c <= c1; ++c) {
                    sum += base[nrow + c];
                }
            }
            accum[row_offset + j] = sum;
        }
    }
}
