/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5336
 * Dataset record id: teacher::codenet_d40dd9458c1ab2be_variant_b::grounded_direct_v1
 * sample_id: codenet_d40dd9458c1ab2be_variant_b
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
void blocked_cross_stencil_sum(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    const int block = 8;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                int row_off = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = row_off + c;
                    int sum = src[idx];

                    if (r > 0) sum += src[idx - cols];
                    if (r + 1 < rows) sum += src[idx + cols];
                    if (c > 0) sum += src[idx - 1];
                    if (c + 1 < cols) sum += src[idx + 1];

                    dst[idx] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_cross_stencil_sum(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    const int block = 8;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                int row_off = r * cols;
                const int *row = src + row_off;
                int *drow = dst + row_off;
                const int *up = (r > 0) ? (row - cols) : (const int *)0;
                const int *down = (r + 1 < rows) ? (row + cols) : (const int *)0;

                int main_start = bc;
                if (main_start < 1) main_start = 1;

                int main_end = c_end;
                if (main_end > cols - 1) main_end = cols - 1;

                for (int c = bc; c < main_start; ++c) {
                    int sum = row[c];
                    if (up) sum += up[c];
                    if (down) sum += down[c];
                    if (c > 0) sum += row[c - 1];
                    if (c + 1 < cols) sum += row[c + 1];
                    drow[c] = sum;
                }

                int c = main_start;
                while (c < main_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(main_end - c));

                    vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row + c - 1), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row + c + 1), vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vleft, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                    if (up) {
                        vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(up + c), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    }
                    if (down) {
                        vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(down + c), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                    }

                    __riscv_vse32_v_i32m1((int32_t *)(drow + c), vsum, vl);
                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    int sum = row[c];
                    if (up) sum += up[c];
                    if (down) sum += down[c];
                    if (c > 0) sum += row[c - 1];
                    if (c + 1 < cols) sum += row[c + 1];
                    drow[c] = sum;
                }
            }
        }
    }
}
