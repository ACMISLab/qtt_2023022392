/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6591
 * Dataset record id: teacher::codenet_1d0ba15b043347cb_variant_b::typed_lane_retry_v1
 * sample_id: codenet_1d0ba15b043347cb_variant_b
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
int sum_block_even_ordered(const int *matrix, int rows, int cols, int block_rows, int block_cols) {
    if (!matrix || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) return 0;
    if (block_cols > 256 || block_rows > 256 / block_cols) return 0;

    int total = 0;
    int buf[256];

    for (int r0 = 0; r0 < rows; r0 += block_rows) {
        int r_end = r0 + block_rows;
        if (r_end > rows) r_end = rows;

        for (int c0 = 0; c0 < cols; c0 += block_cols) {
            int c_end = c0 + block_cols;
            if (c_end > cols) c_end = cols;

            int n = 0;
            for (int r = r0; r < r_end; ++r) {
                const int *row = matrix + r * cols;
                for (int c = c0; c < c_end; ++c) {
                    buf[n++] = row[c];
                }
            }

            for (int i = 1; i < n; ++i) {
                int key = buf[i];
                int j = i - 1;
                while (j >= 0 && buf[j] > key) {
                    buf[j + 1] = buf[j];
                    --j;
                }
                buf[j + 1] = key;
            }

            for (int i = 0; i < n; i += 2) {
                total += buf[i];
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_block_even_ordered(const int *matrix, int rows, int cols, int block_rows, int block_cols)
{
    if (!matrix || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) return 0;
    if (block_cols > 256 || block_rows > 256 / block_cols) return 0;

    int total = 0;
    int buf[256];
    int tmp[256];

    for (int r0 = 0; r0 < rows; r0 += block_rows) {
        int r_end = r0 + block_rows;
        if (r_end > rows) r_end = rows;

        for (int c0 = 0; c0 < cols; c0 += block_cols) {
            int c_end = c0 + block_cols;
            if (c_end > cols) c_end = cols;

            int n = 0;
            for (int r = r0; r < r_end; ++r) {
                const int *row = matrix + r * cols;
                int c = c0;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row + c, vl);
                    __riscv_vse32_v_i32m1(buf + n, v, vl);
                    c += (int)vl;
                    n += (int)vl;
                }
            }

            int *src = buf;
            int *dst = tmp;
            for (int pass = 0; pass < 4; ++pass) {
                int count[256] = {0};
                const int shift = pass * 8;

                for (int i = 0; i < n; ++i) {
                    unsigned k = ((unsigned)src[i]) ^ 0x80000000u;
                    count[(k >> shift) & 255u] += 1;
                }

                int sum = 0;
                for (int b = 0; b < 256; ++b) {
                    int c = count[b];
                    count[b] = sum;
                    sum += c;
                }

                for (int i = 0; i < n; ++i) {
                    unsigned k = ((unsigned)src[i]) ^ 0x80000000u;
                    unsigned b = (k >> shift) & 255u;
                    dst[count[b]++] = src[i];
                }

                int *t = src;
                src = dst;
                dst = t;
            }
            if (src != buf) {
                for (int i = 0; i < n; ++i) buf[i] = src[i];
            }

            int even_n = (n + 1) >> 1;
            if (even_n > 0) {
                size_t vlmax = __riscv_vsetvlmax_e32m1();
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
                int i = 0;
                ptrdiff_t stride = (ptrdiff_t)(2 * (int)sizeof(int));
                for (; i + (int)vlmax <= even_n; i += (int)vlmax) {
                    vint32m1_t v = __riscv_vlse32_v_i32m1(buf + (i * 2), stride, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                }

                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(
                    vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
                int partial = __riscv_vmv_x_s_i32m1_i32(red);
                for (; i < even_n; ++i) {
                    partial += buf[i * 2];
                }
                total += partial;
            }
        }
    }

    return total;
}
