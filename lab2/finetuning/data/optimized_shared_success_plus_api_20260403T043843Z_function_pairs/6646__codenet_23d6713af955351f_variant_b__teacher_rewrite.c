/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6646
 * Dataset record id: teacher::codenet_23d6713af955351f_variant_b::minimal_main_loop_v1
 * sample_id: codenet_23d6713af955351f_variant_b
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
void blockwise_neighbor_relax(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row = src + r * cols;
                const int *up = (r > 0) ? (src + (r - 1) * cols) : row;
                const int *down = (r + 1 < rows) ? (src + (r + 1) * cols) : row;
                int *out = dst + r * cols;

                for (int c = bc; c < c_end; ++c) {
                    int center = row[c];
                    int left = (c > 0) ? row[c - 1] : center;
                    int right = (c + 1 < cols) ? row[c + 1] : center;
                    int mix = center * 4 + up[c] + down[c] + left + right;
                    out[c] = mix / 8;
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out = dst + r * cols;
        for (int i = 0; i < cols - 1; ++i) {
            if (out[i] > out[i + 1]) {
                int tmp = out[i];
                out[i] = out[i + 1];
                out[i + 1] = tmp;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blockwise_neighbor_relax(const int *src, int *dst, int rows, int cols, int block_h, int block_w)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row = src + r * cols;
                const int *up = (r > 0) ? (src + (r - 1) * cols) : row;
                const int *down = (r + 1 < rows) ? (src + (r + 1) * cols) : row;
                int *out = dst + r * cols;

                int c = bc;
                if (c < c_end && c == 0) {
                    int center = row[c];
                    int left = center;
                    int right = (c + 1 < cols) ? row[c + 1] : center;
                    int mix = center * 4 + up[c] + down[c] + left + right;
                    out[c] = mix / 8;
                    ++c;
                }

                int vec_end = c_end;
                if (vec_end == cols) {
                    vec_end = cols - 1;
                }

                while (c < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                    vint32m1_t vcenter = __riscv_vle32_v_i32m1(row + c, vl);
                    vint32m1_t vup = __riscv_vle32_v_i32m1(up + c, vl);
                    vint32m1_t vdown = __riscv_vle32_v_i32m1(down + c, vl);
                    vint32m1_t vleft = __riscv_vle32_v_i32m1(row + c - 1, vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(row + c + 1, vl);

                    vint32m1_t vmix = __riscv_vadd_vv_i32m1(vcenter, vcenter, vl);
                    vmix = __riscv_vadd_vv_i32m1(vmix, vmix, vl);
                    vmix = __riscv_vadd_vv_i32m1(vmix, vup, vl);
                    vmix = __riscv_vadd_vv_i32m1(vmix, vdown, vl);
                    vmix = __riscv_vadd_vv_i32m1(vmix, vleft, vl);
                    vmix = __riscv_vadd_vv_i32m1(vmix, vright, vl);
                    vmix = __riscv_vdiv_vx_i32m1(vmix, 8, vl);

                    __riscv_vse32_v_i32m1(out + c, vmix, vl);

                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    int center = row[c];
                    int left = (c > 0) ? row[c - 1] : center;
                    int right = (c + 1 < cols) ? row[c + 1] : center;
                    int mix = center * 4 + up[c] + down[c] + left + right;
                    out[c] = mix / 8;
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out = dst + r * cols;
        for (int i = 0; i < cols - 1; ++i) {
            if (out[i] > out[i + 1]) {
                int tmp = out[i];
                out[i] = out[i + 1];
                out[i + 1] = tmp;
            }
        }
    }
}
