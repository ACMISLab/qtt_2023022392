/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0288
 * Dataset record id: teacher::codenet_00199718a2e52a2f_variant_b::grounded_direct_v1
 * sample_id: codenet_00199718a2e52a2f_variant_b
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
void accumulate_unique_3x3(const int *src, int rows, int cols, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int window[9];
            int n = 0;

            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            window[n] = src[rr * cols + cc];
                            n += 1;
                        }
                        cc += 1;
                    }
                }
                rr += 1;
            }

            int i = 1;
            while (i < n) {
                int item = window[i];
                int pos = i - 1;
                while (pos >= 0 && window[pos] > item) {
                    window[pos + 1] = window[pos];
                    pos -= 1;
                }
                window[pos + 1] = item;
                i += 1;
            }

            int sum = 0;
            int pos = 0;
            while (pos < n) {
                int item = window[pos];
                sum += item;
                pos += 1;
                while (pos < n && item == window[pos]) {
                    pos += 1;
                }
            }

            dst[r * cols + c] = sum;
            c += 1;
        }
        r += 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_unique_3x3(const int *src, int rows, int cols, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int window[9];
                int n = 0;

                for (int rr = r - 1; rr <= r + 1; rr++) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int cc = c - 1; cc <= c + 1; cc++) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        window[n] = src[rr * cols + cc];
                        n += 1;
                    }
                }

                for (int i = 1; i < n; i++) {
                    int item = window[i];
                    int pos = i - 1;
                    while (pos >= 0 && window[pos] > item) {
                        window[pos + 1] = window[pos];
                        pos -= 1;
                    }
                    window[pos + 1] = item;
                }

                int sum = 0;
                for (int pos = 0; pos < n;) {
                    int item = window[pos];
                    sum += item;
                    pos += 1;
                    while (pos < n && window[pos] == item) {
                        pos += 1;
                    }
                }

                dst[r * cols + c] = sum;
            }
        }
        return;
    }

    for (int c = 0; c < cols; c++) {
        int window[9];
        int n = 0;

        for (int rr = -1; rr <= 1; rr++) {
            int r = rr;
            if (r < 0 || r >= rows) {
                continue;
            }
            for (int cc = c - 1; cc <= c + 1; cc++) {
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                window[n] = src[r * cols + cc];
                n += 1;
            }
        }

        for (int i = 1; i < n; i++) {
            int item = window[i];
            int pos = i - 1;
            while (pos >= 0 && window[pos] > item) {
                window[pos + 1] = window[pos];
                pos -= 1;
            }
            window[pos + 1] = item;
        }

        int sum = 0;
        for (int pos = 0; pos < n;) {
            int item = window[pos];
            sum += item;
            pos += 1;
            while (pos < n && window[pos] == item) {
                pos += 1;
            }
        }
        dst[c] = sum;
    }

    for (int r = 1; r < rows - 1; r++) {
        {
            int c = 0;
            int window[9];
            int n = 0;

            for (int rr = r - 1; rr <= r + 1; rr++) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int cc = -1; cc <= 1; cc++) {
                    int col = c + cc;
                    if (col < 0 || col >= cols) {
                        continue;
                    }
                    window[n] = src[rr * cols + col];
                    n += 1;
                }
            }

            for (int i = 1; i < n; i++) {
                int item = window[i];
                int pos = i - 1;
                while (pos >= 0 && window[pos] > item) {
                    window[pos + 1] = window[pos];
                    pos -= 1;
                }
                window[pos + 1] = item;
            }

            int sum = 0;
            for (int pos = 0; pos < n;) {
                int item = window[pos];
                sum += item;
                pos += 1;
                while (pos < n && window[pos] == item) {
                    pos += 1;
                }
            }
            dst[r * cols] = sum;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const int *rowm1 = src + (r - 1) * cols + (c - 1);
            const int *row0 = src + r * cols + (c - 1);
            const int *rowp1 = src + (r + 1) * cols + (c - 1);

            vint32m1_t w0 = __riscv_vle32_v_i32m1(rowm1, vl);
            vint32m1_t w1 = __riscv_vle32_v_i32m1(rowm1 + 1, vl);
            vint32m1_t w2 = __riscv_vle32_v_i32m1(rowm1 + 2, vl);
            vint32m1_t w3 = __riscv_vle32_v_i32m1(row0, vl);
            vint32m1_t w4 = __riscv_vle32_v_i32m1(row0 + 1, vl);
            vint32m1_t w5 = __riscv_vle32_v_i32m1(row0 + 2, vl);
            vint32m1_t w6 = __riscv_vle32_v_i32m1(rowp1, vl);
            vint32m1_t w7 = __riscv_vle32_v_i32m1(rowp1 + 1, vl);
            vint32m1_t w8 = __riscv_vle32_v_i32m1(rowp1 + 2, vl);

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w0, w1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w0, w1, vl);
                w0 = mn;
                w1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w1, w2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w1, w2, vl);
                w1 = mn;
                w2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w2, w3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w2, w3, vl);
                w2 = mn;
                w3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w3, w4, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w3, w4, vl);
                w3 = mn;
                w4 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w4, w5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w4, w5, vl);
                w4 = mn;
                w5 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w5, w6, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w5, w6, vl);
                w5 = mn;
                w6 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w6, w7, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w6, w7, vl);
                w6 = mn;
                w7 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w7, w8, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w7, w8, vl);
                w7 = mn;
                w8 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w0, w1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w0, w1, vl);
                w0 = mn;
                w1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w1, w2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w1, w2, vl);
                w1 = mn;
                w2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w2, w3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w2, w3, vl);
                w2 = mn;
                w3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w3, w4, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w3, w4, vl);
                w3 = mn;
                w4 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w4, w5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w4, w5, vl);
                w4 = mn;
                w5 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w5, w6, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w5, w6, vl);
                w5 = mn;
                w6 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w6, w7, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w6, w7, vl);
                w6 = mn;
                w7 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w0, w1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w0, w1, vl);
                w0 = mn;
                w1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w1, w2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w1, w2, vl);
                w1 = mn;
                w2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w2, w3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w2, w3, vl);
                w2 = mn;
                w3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w3, w4, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w3, w4, vl);
                w3 = mn;
                w4 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w4, w5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w4, w5, vl);
                w4 = mn;
                w5 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w5, w6, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w5, w6, vl);
                w5 = mn;
                w6 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w0, w1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w0, w1, vl);
                w0 = mn;
                w1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w1, w2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w1, w2, vl);
                w1 = mn;
                w2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w2, w3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w2, w3, vl);
                w2 = mn;
                w3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w3, w4, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w3, w4, vl);
                w3 = mn;
                w4 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w4, w5, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w4, w5, vl);
                w4 = mn;
                w5 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w0, w1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w0, w1, vl);
                w0 = mn;
                w1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w1, w2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w1, w2, vl);
                w1 = mn;
                w2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w2, w3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w2, w3, vl);
                w2 = mn;
                w3 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w3, w4, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w3, w4, vl);
                w3 = mn;
                w4 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w0, w1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w0, w1, vl);
                w0 = mn;
                w1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w1, w2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w1, w2, vl);
                w1 = mn;
                w2 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w2, w3, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w2, w3, vl);
                w2 = mn;
                w3 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w0, w1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w0, w1, vl);
                w0 = mn;
                w1 = mx;
            }
            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w1, w2, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w1, w2, vl);
                w1 = mn;
                w2 = mx;
            }

            {
                vint32m1_t mn = __riscv_vmin_vv_i32m1(w0, w1, vl);
                vint32m1_t mx = __riscv_vmax_vv_i32m1(w0, w1, vl);
                w0 = mn;
                w1 = mx;
            }

            vint32m1_t vsum = w0;
            vbool32_t diff1 = __riscv_vmsne_vv_i32m1_b32(w1, w0, vl);
            vsum = __riscv_vadd_vv_i32m1_m(diff1, vsum, w1, vl);
            vbool32_t diff2 = __riscv_vmsne_vv_i32m1_b32(w2, w1, vl);
            vsum = __riscv_vadd_vv_i32m1_m(diff2, vsum, w2, vl);
            vbool32_t diff3 = __riscv_vmsne_vv_i32m1_b32(w3, w2, vl);
            vsum = __riscv_vadd_vv_i32m1_m(diff3, vsum, w3, vl);
            vbool32_t diff4 = __riscv_vmsne_vv_i32m1_b32(w4, w3, vl);
            vsum = __riscv_vadd_vv_i32m1_m(diff4, vsum, w4, vl);
            vbool32_t diff5 = __riscv_vmsne_vv_i32m1_b32(w5, w4, vl);
            vsum = __riscv_vadd_vv_i32m1_m(diff5, vsum, w5, vl);
            vbool32_t diff6 = __riscv_vmsne_vv_i32m1_b32(w6, w5, vl);
            vsum = __riscv_vadd_vv_i32m1_m(diff6, vsum, w6, vl);
            vbool32_t diff7 = __riscv_vmsne_vv_i32m1_b32(w7, w6, vl);
            vsum = __riscv_vadd_vv_i32m1_m(diff7, vsum, w7, vl);
            vbool32_t diff8 = __riscv_vmsne_vv_i32m1_b32(w8, w7, vl);
            vsum = __riscv_vadd_vv_i32m1_m(diff8, vsum, w8, vl);

            __riscv_vse32_v_i32m1(dst + r * cols + c, vsum, vl);
            c += (int)vl;
        }

        {
            int c = cols - 1;
            int window[9];
            int n = 0;

            for (int rr = r - 1; rr <= r + 1; rr++) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int cc = -1; cc <= 1; cc++) {
                    int col = c + cc;
                    if (col < 0 || col >= cols) {
                        continue;
                    }
                    window[n] = src[rr * cols + col];
                    n += 1;
                }
            }

            for (int i = 1; i < n; i++) {
                int item = window[i];
                int pos = i - 1;
                while (pos >= 0 && window[pos] > item) {
                    window[pos + 1] = window[pos];
                    pos -= 1;
                }
                window[pos + 1] = item;
            }

            int sum = 0;
            for (int pos = 0; pos < n;) {
                int item = window[pos];
                sum += item;
                pos += 1;
                while (pos < n && window[pos] == item) {
                    pos += 1;
                }
            }
            dst[r * cols + cols - 1] = sum;
        }
    }

    for (int c = 0; c < cols; c++) {
        int r = rows - 1;
        int window[9];
        int n = 0;

        for (int rr = r - 1; rr <= r + 1; rr++) {
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int cc = c - 1; cc <= c + 1; cc++) {
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                window[n] = src[rr * cols + cc];
                n += 1;
            }
        }

        for (int i = 1; i < n; i++) {
            int item = window[i];
            int pos = i - 1;
            while (pos >= 0 && window[pos] > item) {
                window[pos + 1] = window[pos];
                pos -= 1;
            }
            window[pos + 1] = item;
        }

        int sum = 0;
        for (int pos = 0; pos < n;) {
            int item = window[pos];
            sum += item;
            pos += 1;
            while (pos < n && window[pos] == item) {
                pos += 1;
            }
        }
        dst[r * cols + c] = sum;
    }
}
