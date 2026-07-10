/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4892
 * Dataset record id: teacher::codenet_bf8b1c85c61a1507_variant_b::grounded_direct_v1
 * sample_id: codenet_bf8b1c85c61a1507_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void compute_local_window_sums_from_bit(const int *bit2d, int rows, int cols, int radius, int *out) {
    if (bit2d == 0 || out == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    int stride = cols + 1;
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int top = r + 1 - radius;
            int left = c + 1 - radius;
            int bottom = r + 1 + radius;
            int right = c + 1 + radius;

            if (top < 1) top = 1;
            if (left < 1) left = 1;
            if (bottom > rows) bottom = rows;
            if (right > cols) right = cols;

            int qr[4];
            int qc[4];
            int sign[4];

            qr[0] = bottom;
            qc[0] = right;
            sign[0] = 1;

            qr[1] = top - 1;
            qc[1] = right;
            sign[1] = -1;

            qr[2] = bottom;
            qc[2] = left - 1;
            sign[2] = -1;

            qr[3] = top - 1;
            qc[3] = left - 1;
            sign[3] = 1;

            int k = 0;
            int window_sum = 0;
            while (k < 4) {
                int rr = qr[k];
                int partial = 0;
                while (rr > 0) {
                    int cc = qc[k];
                    while (cc > 0) {
                        partial += bit2d[rr * stride + cc];
                        cc -= (cc & -cc);
                    }
                    rr -= (rr & -rr);
                }
                window_sum += sign[k] * partial;
                k++;
            }

            out[r * cols + c] = window_sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_local_window_sums_from_bit(const int *bit2d, int rows, int cols, int radius, int *out)
{
    if (bit2d == 0 || out == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return;
    }

    extern void *malloc(unsigned long);
    extern void free(void *);

    const int stride = cols + 1;
    const unsigned long total = (unsigned long)(rows + 1) * (unsigned long)stride;
    int *pref = (int *)malloc(total * (unsigned long)sizeof(int));
    if (pref == 0) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int top = r + 1 - radius;
                int left = c + 1 - radius;
                int bottom = r + 1 + radius;
                int right = c + 1 + radius;

                if (top < 1) top = 1;
                if (left < 1) left = 1;
                if (bottom > rows) bottom = rows;
                if (right > cols) right = cols;

                int qr[4];
                int qc[4];
                int sign[4];

                qr[0] = bottom;
                qc[0] = right;
                sign[0] = 1;

                qr[1] = top - 1;
                qc[1] = right;
                sign[1] = -1;

                qr[2] = bottom;
                qc[2] = left - 1;
                sign[2] = -1;

                qr[3] = top - 1;
                qc[3] = left - 1;
                sign[3] = 1;

                int window_sum = 0;
                for (int k = 0; k < 4; ++k) {
                    int rr = qr[k];
                    int partial = 0;
                    while (rr > 0) {
                        int cc = qc[k];
                        while (cc > 0) {
                            partial += bit2d[rr * stride + cc];
                            cc -= (cc & -cc);
                        }
                        rr -= (rr & -rr);
                    }
                    window_sum += sign[k] * partial;
                }
                out[r * cols + c] = window_sum;
            }
        }
        return;
    }

    for (int j = 0; j <= cols; ++j) {
        pref[j] = 0;
    }
    for (int i = 1; i <= rows; ++i) {
        pref[i * stride] = 0;
    }

    for (int i = 1; i <= rows; ++i) {
        const int base = i * stride;
        for (int j = 1; j <= cols; ++j) {
            const int jj = j - (j & -j);
            pref[base + j] = pref[base + jj] + bit2d[base + j];
        }
    }

    for (int j = 1; j <= cols; ++j) {
        for (int i = 1; i <= rows; ++i) {
            const int ii = i - (i & -i);
            pref[i * stride + j] += pref[ii * stride + j];
        }
    }

    for (int r = 0; r < rows; ++r) {
        int top = r + 1 - radius;
        int bottom = r + 1 + radius;
        if (top < 1) top = 1;
        if (bottom > rows) bottom = rows;

        const int topm1 = top - 1;
        const int *row_bot = pref + bottom * stride;
        const int *row_top = pref + topm1 * stride;

        const int mid_start = radius;
        const int mid_end = cols - radius;

        int c = 0;
        const int left_end = mid_start < cols ? mid_start : cols;
        for (; c < left_end; ++c) {
            int left = c + 1 - radius;
            int right = c + 1 + radius;
            if (left < 1) left = 1;
            if (right > cols) right = cols;
            const int leftm1 = left - 1;

            out[r * cols + c] = row_bot[right] - row_top[right] - row_bot[leftm1] + row_top[leftm1];
        }

        if (mid_start < mid_end) {
            while (c < mid_end) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(mid_end - c));
                const int right_off = c + radius + 1;
                const int leftm1_off = c - radius;

                const vint32m1_t vbr = __riscv_vle32_v_i32m1(row_bot + right_off, vl);
                const vint32m1_t vtr = __riscv_vle32_v_i32m1(row_top + right_off, vl);
                const vint32m1_t vbl = __riscv_vle32_v_i32m1(row_bot + leftm1_off, vl);
                const vint32m1_t vtl = __riscv_vle32_v_i32m1(row_top + leftm1_off, vl);

                const vint32m1_t va = __riscv_vsub_vv_i32m1(vbr, vtr, vl);
                const vint32m1_t vb = __riscv_vsub_vv_i32m1(vbl, vtl, vl);
                const vint32m1_t vout = __riscv_vsub_vv_i32m1(va, vb, vl);
                __riscv_vse32_v_i32m1(out + r * cols + c, vout, vl);

                c += (int)vl;
            }
        }

        if (c < 0) {
            c = 0;
        }
        for (; c < cols; ++c) {
            int left = c + 1 - radius;
            int right = c + 1 + radius;
            if (left < 1) left = 1;
            if (right > cols) right = cols;
            const int leftm1 = left - 1;

            out[r * cols + c] = row_bot[right] - row_top[right] - row_bot[leftm1] + row_top[leftm1];
        }
    }

    free(pref);
}
