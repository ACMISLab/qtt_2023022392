/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2508
 * Dataset record id: teacher::codenet_5aab3b39ea140b45_variant_b::grounded_direct_v1
 * sample_id: codenet_5aab3b39ea140b45_variant_b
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
void digit_neighborhood_score(const unsigned int *matrix, unsigned int *score, int rows, int cols) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            unsigned int acc = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            unsigned int n = matrix[rr * cols + cc];
                            unsigned int digits = 1;
                            while (n / 10u != 0u) {
                                n /= 10u;
                                ++digits;
                            }
                            acc += digits;
                        }
                        ++cc;
                    }
                }
                ++rr;
            }
            score[r * cols + c] = acc;
            ++c;
        }
        ++r;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void digit_neighborhood_score(const unsigned int *matrix, unsigned int *score, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    size_t total_elems = (size_t)rows * (size_t)cols;
    if ((size_t)rows != 0 && total_elems / (size_t)rows != (size_t)cols) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                unsigned int acc = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        unsigned int n = matrix[rr * cols + cc];
                        unsigned int digits = 1U;
                        while (n / 10U != 0U) {
                            n /= 10U;
                            ++digits;
                        }
                        acc += digits;
                    }
                }
                score[r * cols + c] = acc;
            }
        }
        return;
    }

    extern void *malloc(size_t);
    extern void free(void *);
    unsigned int *digits = (unsigned int *)malloc(total_elems * sizeof(unsigned int));
    if (digits == 0) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                unsigned int acc = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        unsigned int n = matrix[rr * cols + cc];
                        unsigned int d = 1U;
                        while (n / 10U != 0U) {
                            n /= 10U;
                            ++d;
                        }
                        acc += d;
                    }
                }
                score[r * cols + c] = acc;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const unsigned int *in_row = matrix + (size_t)r * (size_t)cols;
        unsigned int *dig_row = digits + (size_t)r * (size_t)cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vuint32m1_t vin = __riscv_vle32_v_u32m1(in_row + c, vl);
            vuint32m1_t vdigits = __riscv_vmv_v_x_u32m1(1U, vl);
            vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0U, vl);

            vbool32_t m10 = __riscv_vmsgeu_vx_u32m1_b32(vin, 10U, vl);
            vbool32_t m100 = __riscv_vmsgeu_vx_u32m1_b32(vin, 100U, vl);
            vbool32_t m1k = __riscv_vmsgeu_vx_u32m1_b32(vin, 1000U, vl);
            vbool32_t m10k = __riscv_vmsgeu_vx_u32m1_b32(vin, 10000U, vl);
            vbool32_t m100k = __riscv_vmsgeu_vx_u32m1_b32(vin, 100000U, vl);
            vbool32_t m1m = __riscv_vmsgeu_vx_u32m1_b32(vin, 1000000U, vl);
            vbool32_t m10m = __riscv_vmsgeu_vx_u32m1_b32(vin, 10000000U, vl);
            vbool32_t m100m = __riscv_vmsgeu_vx_u32m1_b32(vin, 100000000U, vl);
            vbool32_t m1b = __riscv_vmsgeu_vx_u32m1_b32(vin, 1000000000U, vl);

            vuint32m1_t inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m10, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m100, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m1k, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m10k, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m100k, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m1m, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m10m, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m100m, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);
            inc = __riscv_vmerge_vxm_u32m1(vzero, 1U, m1b, vl);
            vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);

            __riscv_vse32_v_u32m1(dig_row + c, vdigits, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                unsigned int acc = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const unsigned int *drow = digits + (size_t)rr * (size_t)cols;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        acc += drow[cc];
                    }
                }
                score[r * cols + c] = acc;
            }
        }
        free(digits);
        return;
    }

    int r0 = 0;
    for (int c = 0; c < cols; ++c) {
        unsigned int acc = 0;
        for (int rr = r0 - 1; rr <= r0 + 1; ++rr) {
            if (rr < 0 || rr >= rows) {
                continue;
            }
            const unsigned int *drow = digits + (size_t)rr * (size_t)cols;
            for (int cc = c - 1; cc <= c + 1; ++cc) {
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                acc += drow[cc];
            }
        }
        score[r0 * cols + c] = acc;
    }

    int r_last = rows - 1;
    for (int c = 0; c < cols; ++c) {
        unsigned int acc = 0;
        for (int rr = r_last - 1; rr <= r_last + 1; ++rr) {
            if (rr < 0 || rr >= rows) {
                continue;
            }
            const unsigned int *drow = digits + (size_t)rr * (size_t)cols;
            for (int cc = c - 1; cc <= c + 1; ++cc) {
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                acc += drow[cc];
            }
        }
        score[r_last * cols + c] = acc;
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            unsigned int acc = 0;
            int c = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                const unsigned int *drow = digits + (size_t)rr * (size_t)cols;
                acc += drow[0];
                acc += drow[1];
            }
            score[r * cols + 0] = acc;
        }

        {
            unsigned int acc = 0;
            int c = cols - 1;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                const unsigned int *drow = digits + (size_t)rr * (size_t)cols;
                acc += drow[c - 1];
                acc += drow[c];
            }
            score[r * cols + c] = acc;
        }

        const unsigned int *d0 = digits + (size_t)(r - 1) * (size_t)cols;
        const unsigned int *d1 = digits + (size_t)r * (size_t)cols;
        const unsigned int *d2 = digits + (size_t)(r + 1) * (size_t)cols;
        unsigned int *out_row = score + (size_t)r * (size_t)cols;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vuint32m1_t sum = __riscv_vle32_v_u32m1(d0 + c - 1, vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vle32_v_u32m1(d0 + c, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vle32_v_u32m1(d0 + c + 1, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vle32_v_u32m1(d1 + c - 1, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vle32_v_u32m1(d1 + c, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vle32_v_u32m1(d1 + c + 1, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vle32_v_u32m1(d2 + c - 1, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vle32_v_u32m1(d2 + c, vl), vl);
            sum = __riscv_vadd_vv_u32m1(sum, __riscv_vle32_v_u32m1(d2 + c + 1, vl), vl);
            __riscv_vse32_v_u32m1(out_row + c, sum, vl);
            c += (int)vl;
        }
    }

    free(digits);
}
