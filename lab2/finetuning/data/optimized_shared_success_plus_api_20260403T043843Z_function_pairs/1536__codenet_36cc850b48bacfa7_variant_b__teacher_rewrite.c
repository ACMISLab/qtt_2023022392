/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1536
 * Dataset record id: teacher::codenet_36cc850b48bacfa7_variant_b::grounded_direct_v1
 * sample_id: codenet_36cc850b48bacfa7_variant_b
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
int uppercase_neighborhood_sum(const char *input, int rows, int cols, int *out_sum)
{
    int changed = 0;
    if (input == 0 || out_sum == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            unsigned char ch = (unsigned char)input[base + c];
            if (ch >= 'a' && ch <= 'z') {
                ++changed;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r0; rr <= r1; ++rr) {
                int row_base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    unsigned char ch = (unsigned char)input[row_base + cc];
                    if (ch >= 'a' && ch <= 'z') {
                        ch = (unsigned char)(ch - ('a' - 'A'));
                    }
                    sum += (int)ch;
                }
            }

            out_sum[r * cols + c] = sum;
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int uppercase_neighborhood_sum(const char *input, int rows, int cols, int *out_sum)
{
    int changed = 0;
    if (input == 0 || out_sum == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

void *malloc(size_t);
void free(void *);

    int32_t *val_buf = (int32_t *)malloc((size_t)cols * sizeof(int32_t));
    int32_t *h_prev = (int32_t *)malloc((size_t)cols * sizeof(int32_t));
    int32_t *h_cur  = (int32_t *)malloc((size_t)cols * sizeof(int32_t));
    int32_t *h_next = (int32_t *)malloc((size_t)cols * sizeof(int32_t));
    if (val_buf == 0 || h_prev == 0 || h_cur == 0 || h_next == 0) {
        if (val_buf) free(val_buf);
        if (h_prev) free(h_prev);
        if (h_cur) free(h_cur);
        if (h_next) free(h_next);
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            unsigned char ch = (unsigned char)input[row_base + c];
            if (ch >= (unsigned char)'a' && ch <= (unsigned char)'z') {
                ++changed;
                ch = (unsigned char)(ch - (unsigned char)('a' - 'A'));
            }
            val_buf[c] = (int32_t)ch;
        }

        int32_t *hout = (r == 0) ? h_cur : h_next;

        if (cols == 1) {
            hout[0] = val_buf[0];
        } else if (cols == 2) {
            int32_t s = val_buf[0] + val_buf[1];
            hout[0] = s;
            hout[1] = s;
        } else {
            hout[0] = val_buf[0] + val_buf[1];
            hout[cols - 1] = val_buf[cols - 2] + val_buf[cols - 1];

            int idx = 1;
            size_t remaining = (size_t)(cols - 2);
            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t vleft  = __riscv_vle32_v_i32m1((const int32_t *)(val_buf + (idx - 1)), vl);
                vint32m1_t vmid   = __riscv_vle32_v_i32m1((const int32_t *)(val_buf + idx), vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(val_buf + (idx + 1)), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vleft, vmid, vl), vright, vl);
                __riscv_vse32_v_i32m1((int32_t *)(hout + idx), vsum, vl);
                idx += (int)vl;
                remaining -= vl;
            }
        }

        if (r == 0) {
            if (rows == 1) {
                int out_base = 0;
                int c = 0;
                size_t remaining = (size_t)cols;
                while (remaining) {
                    size_t vl = __riscv_vsetvl_e32m1(remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(h_cur + c), vl);
                    __riscv_vse32_v_i32m1((int32_t *)((int32_t *)out_sum + out_base + c), v, vl);
                    c += (int)vl;
                    remaining -= vl;
                }
                break;
            }
            continue;
        }

        int out_row = r - 1;
        int out_base = out_row * cols;

        if (out_row == 0) {
            int c = 0;
            size_t remaining = (size_t)cols;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(h_cur + c), vl);
                vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(h_next + c), vl);
                vint32m1_t vs = __riscv_vadd_vv_i32m1(va, vb, vl);
                __riscv_vse32_v_i32m1((int32_t *)((int32_t *)out_sum + out_base + c), vs, vl);
                c += (int)vl;
                remaining -= vl;
            }
        } else {
            int c = 0;
            size_t remaining = (size_t)cols;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(h_prev + c), vl);
                vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(h_cur + c), vl);
                vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(h_next + c), vl);
                vint32m1_t vs = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(va, vb, vl), vc, vl);
                __riscv_vse32_v_i32m1((int32_t *)((int32_t *)out_sum + out_base + c), vs, vl);
                c += (int)vl;
                remaining -= vl;
            }
        }

        int32_t *tmp = h_prev;
        h_prev = h_cur;
        h_cur = h_next;
        h_next = tmp;
    }

    if (rows >= 2) {
        int out_row = rows - 1;
        int out_base = out_row * cols;
        int c = 0;
        size_t remaining = (size_t)cols;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(h_prev + c), vl);
            vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(h_cur + c), vl);
            vint32m1_t vs = __riscv_vadd_vv_i32m1(va, vb, vl);
            __riscv_vse32_v_i32m1((int32_t *)((int32_t *)out_sum + out_base + c), vs, vl);
            c += (int)vl;
            remaining -= vl;
        }
    }

    free(val_buf);
    free(h_prev);
    free(h_cur);
    free(h_next);

    return changed;
}
