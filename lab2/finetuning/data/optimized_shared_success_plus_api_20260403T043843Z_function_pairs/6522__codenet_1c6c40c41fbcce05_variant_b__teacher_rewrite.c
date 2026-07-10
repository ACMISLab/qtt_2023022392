/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6522
 * Dataset record id: teacher::codenet_1c6c40c41fbcce05_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1c6c40c41fbcce05_variant_b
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
int decode_lines_and_stencil5(const char *stream, int rows, int cols, int stride, int *grid, int *stencil_out)
{
    if (!stream || !grid || !stencil_out || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int r = 0;
    int pos = 0;

    while (r < rows) {
        int c = 0;

        while (c < cols && stream[pos] != '\0' && stream[pos] != '\n') {
            char ch = stream[pos++];
            int value = 0;

            if (ch >= '0' && ch <= '9') {
                value = ch - '0';
            } else if (ch >= 'A' && ch <= 'Z') {
                value = ch - 'A' + 10;
            } else if (ch >= 'a' && ch <= 'z') {
                value = ch - 'a' + 10;
            }

            grid[r * stride + c] = value;
            c++;
        }

        while (c < cols) {
            grid[r * stride + c] = 0;
            c++;
        }

        if (stream[pos] == '\n') {
            pos++;
        }

        if (stream[pos] == '\0') {
            r++;
            while (r < rows) {
                c = 0;
                while (c < cols) {
                    grid[r * stride + c] = 0;
                    c++;
                }
                r++;
            }
            break;
        }

        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * stride + c;
            int sum = grid[idx];

            if (r > 0) {
                sum += grid[(r - 1) * stride + c];
            }
            if (r + 1 < rows) {
                sum += grid[(r + 1) * stride + c];
            }
            if (c > 0) {
                sum += grid[r * stride + (c - 1)];
            }
            if (c + 1 < cols) {
                sum += grid[r * stride + (c + 1)];
            }

            stencil_out[idx] = sum;
            c++;
        }
        r++;
    }

    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode_lines_and_stencil5(const char *stream, int rows, int cols, int stride, int *grid, int *stencil_out)
{
    if (!stream || !grid || !stencil_out || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int r = 0;
    int pos = 0;

    while (r < rows) {
        int c = 0;

        while (c < cols && stream[pos] != '\0' && stream[pos] != '\n') {
            char ch = stream[pos++];
            int value = 0;

            if (ch >= '0' && ch <= '9') {
                value = ch - '0';
            } else if (ch >= 'A' && ch <= 'Z') {
                value = ch - 'A' + 10;
            } else if (ch >= 'a' && ch <= 'z') {
                value = ch - 'a' + 10;
            }

            grid[r * stride + c] = value;
            c++;
        }

        while (c < cols) {
            grid[r * stride + c] = 0;
            c++;
        }

        if (stream[pos] == '\n') {
            pos++;
        }

        if (stream[pos] == '\0') {
            r++;
            while (r < rows) {
                c = 0;
                while (c < cols) {
                    grid[r * stride + c] = 0;
                    c++;
                }
                r++;
            }
            break;
        }

        r++;
    }

    for (r = 0; r < rows; r++) {
        int row_base = r * stride;
        const int *cur = grid + row_base;
        const int *up = (r > 0) ? (grid + (r - 1) * stride) : (const int *)0;
        const int *down = (r + 1 < rows) ? (grid + (r + 1) * stride) : (const int *)0;
        int *out = stencil_out + row_base;

        if (cols == 1) {
            int sum = cur[0];
            if (up) {
                sum += up[0];
            }
            if (down) {
                sum += down[0];
            }
            out[0] = sum;
            continue;
        }

        {
            int sum0 = cur[0];
            if (up) {
                sum0 += up[0];
            }
            if (down) {
                sum0 += down[0];
            }
            sum0 += cur[1];
            out[0] = sum0;
        }

        int c = 1;
        if (up && down) {
            while (c + 1 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vcur = __riscv_vle32_v_i32m1(cur + c, vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1(up + c, vl);
                vint32m1_t vdown = __riscv_vle32_v_i32m1(down + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(cur + c - 1, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(cur + c + 1, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vup, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                __riscv_vse32_v_i32m1(out + c, vsum, vl);
                c += (int)vl;
            }
        } else if (up) {
            while (c + 1 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vcur = __riscv_vle32_v_i32m1(cur + c, vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1(up + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(cur + c - 1, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(cur + c + 1, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vup, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                __riscv_vse32_v_i32m1(out + c, vsum, vl);
                c += (int)vl;
            }
        } else if (down) {
            while (c + 1 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vcur = __riscv_vle32_v_i32m1(cur + c, vl);
                vint32m1_t vdown = __riscv_vle32_v_i32m1(down + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(cur + c - 1, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(cur + c + 1, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vdown, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                __riscv_vse32_v_i32m1(out + c, vsum, vl);
                c += (int)vl;
            }
        } else {
            while (c + 1 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                vint32m1_t vcur = __riscv_vle32_v_i32m1(cur + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(cur + c - 1, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(cur + c + 1, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                __riscv_vse32_v_i32m1(out + c, vsum, vl);
                c += (int)vl;
            }
        }

        {
            int last = cols - 1;
            int sum_last = cur[last];
            if (up) {
                sum_last += up[last];
            }
            if (down) {
                sum_last += down[last];
            }
            sum_last += cur[last - 1];
            out[last] = sum_last;
        }
    }

    return pos;
}
