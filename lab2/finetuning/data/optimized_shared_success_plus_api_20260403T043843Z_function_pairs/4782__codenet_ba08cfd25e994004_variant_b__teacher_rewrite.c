/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4782
 * Dataset record id: teacher::codenet_ba08cfd25e994004_variant_b::grounded_direct_v1
 * sample_id: codenet_ba08cfd25e994004_variant_b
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
int sync_block_neighbor_accumulate(const int *input, int *output, int rows, int cols,
                                   int row_step, int col_step, int block_h, int block_w, int radius) {
    if (!input || !output || rows <= 0 || cols <= 0 ||
        row_step <= 0 || col_step <= 0 || block_h <= 0 || block_w <= 0 || radius < 0) {
        return -1;
    }

    int base_r = 0;
    int base_c = 0;
    int blocks = 0;

    while (base_r < rows && base_c < cols) {
        int r_limit = base_r + block_h;
        int c_limit = base_c + block_w;
        if (r_limit > rows) r_limit = rows;
        if (c_limit > cols) c_limit = cols;

        int r = base_r;
        while (r < r_limit) {
            int c = base_c;
            while (c < c_limit) {
                int sum = 0;
                int count = 0;
                int nr = r - radius;
                while (nr <= r + radius) {
                    if (nr >= 0 && nr < rows) {
                        int nc = c - radius;
                        while (nc <= c + radius) {
                            if (nc >= 0 && nc < cols) {
                                sum += input[nr * cols + nc];
                                count += 1;
                            }
                            nc += 1;
                        }
                    }
                    nr += 1;
                }

                output[r * cols + c] = input[r * cols + c] + (count > 0 ? (sum / count) : 0);
                c += 1;
            }
            r += 1;
        }

        blocks += 1;

        int next_r = base_r + row_step;
        int next_c = base_c + col_step;

        while (next_r < next_c && next_r < rows) {
            next_r += row_step;
        }
        while (next_c < next_r && next_c < cols) {
            next_c += col_step;
        }

        if (next_r >= rows || next_c >= cols) {
            break;
        }

        base_r = next_r;
        base_c = next_c;
    }

    return blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sync_block_neighbor_accumulate(const int *input, int *output, int rows, int cols, int row_step, int col_step, int block_h, int block_w, int radius)
{
    if (!input || !output || rows <= 0 || cols <= 0 ||
        row_step <= 0 || col_step <= 0 || block_h <= 0 || block_w <= 0 || radius < 0) {
        return -1;
    }

    int base_r = 0;
    int base_c = 0;
    int blocks = 0;

    while (base_r < rows && base_c < cols) {
        int r_limit = base_r + block_h;
        int c_limit = base_c + block_w;
        if (r_limit > rows) r_limit = rows;
        if (c_limit > cols) c_limit = cols;

        for (int r = base_r; r < r_limit; ++r) {
            const int *in_row_center = input + r * cols;
            int *out_row = output + r * cols;

            int nr_start = r - radius;
            if (nr_start < 0) nr_start = 0;
            int nr_end = r + radius;
            if (nr_end >= rows) nr_end = rows - 1;
            int nrows = nr_end - nr_start + 1;
            const int *in_row0 = input + nr_start * cols;

            for (int c = base_c; c < c_limit; ++c) {
                int nc_start = c - radius;
                if (nc_start < 0) nc_start = 0;
                int nc_end = c + radius;
                if (nc_end >= cols) nc_end = cols - 1;
                int len = nc_end - nc_start + 1;

                int count = nrows * len;
                int sum = 0;

                const int *row_ptr = in_row0 + nc_start;
                for (int nr = 0; nr < nrows; ++nr) {
                    int k = 0;
                    size_t vl0 = __riscv_vsetvl_e32m1((size_t)len);
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl0);

                    while (k < len) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - k));
                        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + k), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
                        k += (int)vl;
                    }

                    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl0);
                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, z, vl0);
                    int32_t lane0;
                    __riscv_vse32_v_i32m1(&lane0, red, 1);
                    sum += (int)lane0;

                    row_ptr += cols;
                }

                out_row[c] = in_row_center[c] + (count > 0 ? (sum / count) : 0);
            }
        }

        blocks += 1;

        int next_r = base_r + row_step;
        int next_c = base_c + col_step;

        while (next_r < next_c && next_r < rows) {
            next_r += row_step;
        }
        while (next_c < next_r && next_c < cols) {
            next_c += col_step;
        }

        if (next_r >= rows || next_c >= cols) {
            break;
        }

        base_r = next_r;
        base_c = next_c;
    }

    return blocks;
}
