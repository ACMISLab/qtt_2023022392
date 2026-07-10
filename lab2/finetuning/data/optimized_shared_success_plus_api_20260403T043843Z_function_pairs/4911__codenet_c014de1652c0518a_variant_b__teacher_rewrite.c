/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4911
 * Dataset record id: teacher::codenet_c014de1652c0518a_variant_b::grounded_direct_v1
 * sample_id: codenet_c014de1652c0518a_variant_b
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
int partitioned_block_smooth(const int *in, int *out, int rows, int cols, unsigned pattern)
{
    int coeff[10] = {2, 1, 3, 2, 4, 1, 5, 2, 3, 1};
    int left[10];
    int right[10];
    int lc = 0, rc = 0;
    int i, j, cnt, bits;
    int left_sum = 0, right_sum = 0;
    int order_penalty = 0;
    int total = 0;

    if (!in || !out || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (cnt = 0; cnt < 10; ++cnt) {
        left[cnt] = 0;
        right[cnt] = 0;
    }

    for (cnt = 0, bits = (int)pattern; cnt < 10; ++cnt, bits >>= 1) {
        if (bits & 1) {
            left[lc++] = coeff[cnt];
        } else {
            right[rc++] = coeff[cnt];
        }
    }

    for (i = 0; i < lc; ++i) {
        left_sum += left[i];
    }
    for (i = 0; i < rc; ++i) {
        right_sum += right[i];
    }

    for (i = 1; i < lc; ++i) {
        if (left[i] < left[i - 1]) {
            ++order_penalty;
        }
    }
    for (i = 1; i < rc; ++i) {
        if (right[i] > right[i - 1]) {
            ++order_penalty;
        }
    }

    if (rows < 3 || cols < 3) {
        for (i = 0; i < rows * cols; ++i) {
            out[i] = in[i];
            total += out[i];
        }
        return total;
    }

    for (j = 0; j < cols; ++j) {
        out[j] = in[j];
        out[(rows - 1) * cols + j] = in[(rows - 1) * cols + j];
        total += out[j];
        total += out[(rows - 1) * cols + j];
    }

    for (i = 1; i < rows - 1; ++i) {
        out[i * cols] = in[i * cols];
        out[i * cols + cols - 1] = in[i * cols + cols - 1];
        total += out[i * cols];
        total += out[i * cols + cols - 1];
    }

    for (i = 1; i < rows - 1; i += 2) {
        for (j = 1; j < cols - 1; j += 2) {
            int bi, bj;
            for (bi = 0; bi < 2 && i + bi < rows - 1; ++bi) {
                for (bj = 0; bj < 2 && j + bj < cols - 1; ++bj) {
                    int r = i + bi;
                    int c = j + bj;
                    int idx = r * cols + c;
                    int cross = in[idx - cols] + in[idx + cols] + in[idx - 1] + in[idx + 1];
                    int diag = in[idx - cols - 1] + in[idx - cols + 1]
                             + in[idx + cols - 1] + in[idx + cols + 1];
                    int center = in[idx];
                    int num = cross * (left_sum + 1)
                            + diag * (right_sum + 1)
                            + center * (left_sum - right_sum);
                    int den = 8 + left_sum + right_sum + order_penalty;
                    out[idx] = num / den;
                    total += out[idx];
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partitioned_block_smooth(const int *in, int *out, int rows, int cols, unsigned pattern)
{
    int coeff[10] = {2, 1, 3, 2, 4, 1, 5, 2, 3, 1};
    int left[10];
    int right[10];
    int lc = 0, rc = 0;
    int left_sum = 0, right_sum = 0;
    int order_penalty = 0;
    int total = 0;

    if (!in || !out || rows <= 0 || cols <= 0) {
        return 0;
    }

    {
        int bits = (int)pattern;
        for (int cnt = 0; cnt < 10; ++cnt, bits >>= 1) {
            int v = coeff[cnt];
            if (bits & 1) {
                left[lc++] = v;
            } else {
                right[rc++] = v;
            }
        }
    }

    for (int i = 0; i < lc; ++i) left_sum += left[i];
    for (int i = 0; i < rc; ++i) right_sum += right[i];
    for (int i = 1; i < lc; ++i) order_penalty += (left[i] < left[i - 1]);
    for (int i = 1; i < rc; ++i) order_penalty += (right[i] > right[i - 1]);

    if (rows < 3 || cols < 3) {
        int n = rows * cols;
        for (int p = 0; p < n; ++p) {
            int v = in[p];
            out[p] = v;
            total += v;
        }
        return total;
    }

    {
        int top = 0;
        int bot = (rows - 1) * cols;
        for (int j = 0; j < cols; ++j) {
            int v0 = in[top + j];
            int v1 = in[bot + j];
            out[top + j] = v0;
            out[bot + j] = v1;
            total += v0 + v1;
        }
    }

    {
        int ls1 = left_sum + 1;
        int rs1 = right_sum + 1;
        int lmr = left_sum - right_sum;
        int den = 8 + left_sum + right_sum + order_penalty;

        for (int r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            int v0 = in[base];
            int v1 = in[base + cols - 1];
            out[base] = v0;
            out[base + cols - 1] = v1;
            total += v0 + v1;
        }

        int interior_cols = cols - 2;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior_cols);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        int tail_total = 0;

        for (int r = 1; r < rows - 1; ++r) {
            int base = r * cols;
            int c = 1;
            while (c + (int)vlmax <= cols - 1) {
                const int *ptr_up = in + base - cols + c;
                const int *ptr_down = in + base + cols + c;
                const int *ptr_row = in + base + c;

                vint32m1_t up = __riscv_vle32_v_i32m1(ptr_up, vlmax);
                vint32m1_t down = __riscv_vle32_v_i32m1(ptr_down, vlmax);
                vint32m1_t leftv = __riscv_vle32_v_i32m1(ptr_row - 1, vlmax);
                vint32m1_t rightv = __riscv_vle32_v_i32m1(ptr_row + 1, vlmax);

                vint32m1_t d1 = __riscv_vle32_v_i32m1(ptr_up - 1, vlmax);
                vint32m1_t d2 = __riscv_vle32_v_i32m1(ptr_up + 1, vlmax);
                vint32m1_t d3 = __riscv_vle32_v_i32m1(ptr_down - 1, vlmax);
                vint32m1_t d4 = __riscv_vle32_v_i32m1(ptr_down + 1, vlmax);

                vint32m1_t center = __riscv_vle32_v_i32m1(ptr_row, vlmax);

                vint32m1_t cross = __riscv_vadd_vv_i32m1(up, down, vlmax);
                cross = __riscv_vadd_vv_i32m1(cross, leftv, vlmax);
                cross = __riscv_vadd_vv_i32m1(cross, rightv, vlmax);

                vint32m1_t diag = __riscv_vadd_vv_i32m1(d1, d2, vlmax);
                diag = __riscv_vadd_vv_i32m1(diag, d3, vlmax);
                diag = __riscv_vadd_vv_i32m1(diag, d4, vlmax);

                vint32m1_t num = __riscv_vmul_vx_i32m1(cross, ls1, vlmax);
                num = __riscv_vadd_vv_i32m1(num, __riscv_vmul_vx_i32m1(diag, rs1, vlmax), vlmax);
                num = __riscv_vadd_vv_i32m1(num, __riscv_vmul_vx_i32m1(center, lmr, vlmax), vlmax);

                vint32m1_t vout = __riscv_vdiv_vx_i32m1(num, den, vlmax);
                __riscv_vse32_v_i32m1(out + base + c, vout, vlmax);
                vsum = __riscv_vadd_vv_i32m1(vsum, vout, vlmax);

                c += (int)vlmax;
            }

            for (; c < cols - 1; ++c) {
                int idx = base + c;
                int cross = in[idx - cols] + in[idx + cols] + in[idx - 1] + in[idx + 1];
                int diag = in[idx - cols - 1] + in[idx - cols + 1] + in[idx + cols - 1] + in[idx + cols + 1];
                int center = in[idx];
                int num = cross * ls1 + diag * rs1 + center * lmr;
                int v = num / den;
                out[idx] = v;
                tail_total += v;
            }
        }

        vint32m1_t red0 = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, red0, vlmax);
        int inner_total = 0;
        __riscv_vse32_v_i32m1(&inner_total, red, 1);
        total += inner_total + tail_total;
    }

    return total;
}
