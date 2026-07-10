/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0475
 * Dataset record id: teacher::codenet_0d6bb865c3f0467a_variant_b::grounded_direct_v1
 * sample_id: codenet_0d6bb865c3f0467a_variant_b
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
int compact_duplicate_rows_with_stencil(const int *src, int rows, int cols, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int r = 0;
    int out_r = 0;

    while (r < rows) {
        int next = r + 1;
        while (next < rows) {
            int c = 0;
            int same = 1;
            while (c < cols) {
                if (src[r * cols + c] != src[next * cols + c]) {
                    same = 0;
                    break;
                }
                c++;
            }
            if (!same) {
                break;
            }
            next++;
        }

        int top = (r > 0) ? (r - 1) : r;
        int bottom = (next < rows) ? next : (rows - 1);

        int c = 0;
        while (c < cols) {
            int left = (c > 0) ? (c - 1) : c;
            int right = (c + 1 < cols) ? (c + 1) : c;
            int rr = top;
            int sum = 0;
            int count = 0;

            while (rr <= bottom) {
                int cc = left;
                while (cc <= right) {
                    sum += src[rr * cols + cc];
                    count++;
                    cc++;
                }
                rr++;
            }

            dst[out_r * cols + c] = sum / count;
            c++;
        }

        out_r++;
        r = next;
    }

    return out_r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_duplicate_rows_with_stencil(const int *src, int rows, int cols, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int r = 0;
    int out_r = 0;

    while (r < rows) {
        int next = r + 1;
        while (next < rows) {
            int same = 1;
            const int *row_r = src + r * cols;
            const int *row_n = src + next * cols;
            int c_cmp = 0;
            while (c_cmp < cols) {
                if (row_r[c_cmp] != row_n[c_cmp]) {
                    same = 0;
                    break;
                }
                c_cmp++;
            }
            if (!same) {
                break;
            }
            next++;
        }

        int top = (r > 0) ? (r - 1) : r;
        int bottom = (next < rows) ? next : (rows - 1);
        int window_rows = bottom - top + 1;
        int *out_ptr = dst + out_r * cols;

        if (cols == 1) {
            int sum = 0;
            for (int rr = top; rr <= bottom; rr++) {
                sum += src[rr * cols];
            }
            out_ptr[0] = sum / window_rows;
            out_r++;
            r = next;
            continue;
        }

        int sum_left = 0;
        int sum_right = 0;
        for (int rr = top; rr <= bottom; rr++) {
            const int *row_ptr = src + rr * cols;
            sum_left += row_ptr[0] + row_ptr[1];
            sum_right += row_ptr[cols - 2] + row_ptr[cols - 1];
        }
        {
            int edge_count = window_rows * 2;
            out_ptr[0] = sum_left / edge_count;
            out_ptr[cols - 1] = sum_right / edge_count;
        }

        if (cols > 2) {
            int interior_count = window_rows * 3;
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                for (int rr = top; rr <= bottom; rr++) {
                    const int *row_ptr = src + rr * cols;
                    vint32m1_t vleft = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);
                    vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                    vtmp = __riscv_vadd_vv_i32m1(vtmp, vright, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
                }

                vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum, interior_count, vl);
                __riscv_vse32_v_i32m1(out_ptr + c, vavg, vl);
                c += (int)vl;
            }
        }

        out_r++;
        r = next;
    }

    return out_r;
}
