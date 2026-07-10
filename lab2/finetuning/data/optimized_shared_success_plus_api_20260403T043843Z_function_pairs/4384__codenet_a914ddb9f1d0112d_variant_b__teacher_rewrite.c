/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4384
 * Dataset record id: teacher::codenet_a914ddb9f1d0112d_variant_b::grounded_direct_v1
 * sample_id: codenet_a914ddb9f1d0112d_variant_b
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
void accumulate_digit_weighted_tiles(const char *digits, int rows, int cols,
                                     const int *input, int *scratch, int *output) {
    if (!digits || !input || !scratch || !output || rows <= 0 || cols <= 0) {
        return;
    }

    const int letter_count[10] = {1, 1, 3, 3, 3, 3, 3, 4, 3, 4};
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            output[r * cols + c] = input[r * cols + c];
            c++;
        }
        r++;
    }

    int *src = output;
    int *dst = scratch;
    const char *cp = digits;

    while (*cp != '\0') {
        int d = *cp - '0';
        int weight = 1;
        if (d >= 0 && d <= 9) {
            weight = letter_count[d];
        }

        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                dst[r * cols + c] = src[r * cols + c];
                c++;
            }
            r++;
        }

        int br = 1;
        while (br < rows - 1) {
            int bc = 1;
            while (bc < cols - 1) {
                int rr = br;
                int r_end = br + 2;
                if (r_end > rows - 1) {
                    r_end = rows - 1;
                }

                while (rr < r_end) {
                    int cc = bc;
                    int c_end = bc + 2;
                    if (c_end > cols - 1) {
                        c_end = cols - 1;
                    }

                    while (cc < c_end) {
                        int idx = rr * cols + cc;
                        int center = src[idx] * weight;
                        int north = src[(rr - 1) * cols + cc];
                        int south = src[(rr + 1) * cols + cc];
                        int west = src[rr * cols + (cc - 1)];
                        int east = src[rr * cols + (cc + 1)];
                        dst[idx] = center + north + south + west + east;
                        cc++;
                    }
                    rr++;
                }
                bc += 2;
            }
            br += 2;
        }

        int *tmp = src;
        src = dst;
        dst = tmp;
        cp++;
    }

    if (src != output) {
        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                output[r * cols + c] = src[r * cols + c];
                c++;
            }
            r++;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_digit_weighted_tiles(const char *digits, int rows, int cols, const int *input, int *scratch, int *output)
{
    if (!digits || !input || !scratch || !output || rows <= 0 || cols <= 0) {
        return;
    }

    const int letter_count[10] = {1, 1, 3, 3, 3, 3, 3, 4, 3, 4};
    const size_t total = (size_t)rows * (size_t)cols;

    {
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - idx);
            vint32m1_t v = __riscv_vle32_v_i32m1(input + idx, vl);
            __riscv_vse32_v_i32m1(output + idx, v, vl);
            idx += vl;
        }
    }

    int *src = output;
    int *dst = scratch;
    const char *cp = digits;

    while (*cp != '\0') {
        int d = *cp - '0';
        int weight = 1;
        if ((unsigned)d <= 9u) {
            weight = letter_count[d];
        }

        {
            size_t idx = 0;
            while (idx < total) {
                size_t vl = __riscv_vsetvl_e32m1(total - idx);
                vint32m1_t v = __riscv_vle32_v_i32m1(src + idx, vl);
                __riscv_vse32_v_i32m1(dst + idx, v, vl);
                idx += vl;
            }
        }

        if (rows > 2 && cols > 2) {
            const size_t inner = (size_t)(cols - 2);
            for (int r = 1; r < rows - 1; ++r) {
                const int *row_prev = src + (size_t)(r - 1) * (size_t)cols;
                const int *row_curr = src + (size_t)r * (size_t)cols;
                const int *row_next = src + (size_t)(r + 1) * (size_t)cols;
                int *row_out = dst + (size_t)r * (size_t)cols;

                int c = 1;
                size_t rem = inner;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1(rem);

                    vint32m1_t v_center = __riscv_vle32_v_i32m1(row_curr + c, vl);
                    v_center = __riscv_vmul_vx_i32m1(v_center, weight, vl);

                    vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_center, __riscv_vle32_v_i32m1(row_prev + c, vl), vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, __riscv_vle32_v_i32m1(row_next + c, vl), vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, __riscv_vle32_v_i32m1(row_curr + c - 1, vl), vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, __riscv_vle32_v_i32m1(row_curr + c + 1, vl), vl);

                    __riscv_vse32_v_i32m1(row_out + c, v_sum, vl);

                    c += (int)vl;
                    rem -= vl;
                }
            }
        }

        int *tmp = src;
        src = dst;
        dst = tmp;
        cp++;
    }

    if (src != output) {
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - idx);
            vint32m1_t v = __riscv_vle32_v_i32m1(src + idx, vl);
            __riscv_vse32_v_i32m1(output + idx, v, vl);
            idx += vl;
        }
    }
}
