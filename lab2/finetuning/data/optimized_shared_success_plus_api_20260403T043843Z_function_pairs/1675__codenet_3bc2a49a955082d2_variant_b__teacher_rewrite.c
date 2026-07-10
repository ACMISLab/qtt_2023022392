/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1675
 * Dataset record id: teacher::codenet_3bc2a49a955082d2_variant_b::grounded_direct_v1
 * sample_id: codenet_3bc2a49a955082d2_variant_b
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
void build_biased_fenwick2d(const int *src, int rows, int cols, long long init, long long *tree)
{
    int tree_rows = rows + 1;
    int tree_cols = cols + 1;
    int k = 0;

    while (k < tree_rows * tree_cols) {
        tree[k] = 0;
        k++;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            long long value = (long long)src[r * cols + c] + init;
            int i = r + 1;
            while (i <= rows) {
                int j = c + 1;
                while (j <= cols) {
                    tree[i * tree_cols + j] += value;
                    j += (j & -j);
                }
                i += (i & -i);
            }
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_biased_fenwick2d(const int *src, int rows, int cols, long long init, long long *tree)
{
    int tree_rows = rows + 1;
    int tree_cols = cols + 1;
    int total = tree_rows * tree_cols;
    int k = 0;

    while (k < total) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(total - k));
        vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(tree + k), vz, vl);
        k += (int)vl;
    }

    for (int r = 0; r < rows; ++r) {
        const int32_t *srow = (const int32_t *)src + (ptrdiff_t)r * (ptrdiff_t)cols;
        int64_t *trow = (int64_t *)(tree + (ptrdiff_t)(r + 1) * (ptrdiff_t)tree_cols + 1);
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
            __riscv_vsetvl_e32mf2(vl);
            vint32mf2_t v = __riscv_vle32_v_i32mf2(srow + c, vl);
            __riscv_vsetvl_e64m1(vl);
            vint64m1_t v64 = __riscv_vwcvt_x_x_v_i64m1(v, vl);
            v64 = __riscv_vadd_vx_i64m1(v64, (int64_t)init, vl);
            __riscv_vse64_v_i64m1(trow + c, v64, vl);
            c += (int)vl;
        }
    }

    for (int i = 1; i <= rows; ++i) {
        long long *row = tree + (ptrdiff_t)i * (ptrdiff_t)tree_cols;
        for (int j = 1; j <= cols; ++j) {
            int jj = j + (j & -j);
            if (jj <= cols) {
                row[jj] += row[j];
            }
        }
    }

    for (int i = 1; i <= rows; ++i) {
        int ii = i + (i & -i);
        if (ii > rows) {
            continue;
        }

        long long *src_row = tree + (ptrdiff_t)i * (ptrdiff_t)tree_cols + 1;
        long long *dst_row = tree + (ptrdiff_t)ii * (ptrdiff_t)tree_cols + 1;
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - j));
            vint64m1_t vs = __riscv_vle64_v_i64m1((const int64_t *)(src_row + j), vl);
            vint64m1_t vd = __riscv_vle64_v_i64m1((const int64_t *)(dst_row + j), vl);
            vd = __riscv_vadd_vv_i64m1(vd, vs, vl);
            __riscv_vse64_v_i64m1((int64_t *)(dst_row + j), vd, vl);
            j += (int)vl;
        }
    }
}
