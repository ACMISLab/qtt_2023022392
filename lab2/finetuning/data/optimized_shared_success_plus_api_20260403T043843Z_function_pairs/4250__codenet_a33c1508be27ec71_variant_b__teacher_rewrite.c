/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4250
 * Dataset record id: teacher::codenet_a33c1508be27ec71_variant_b::grounded_direct_v1
 * sample_id: codenet_a33c1508be27ec71_variant_b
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
void accumulate_neighbor_digit_counts(const int *input, int rows, int cols, int *output) {
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int v = input[rr * cols + cc];
                        unsigned int u = (v < 0) ? (unsigned int)(-(v + 1)) + 1u : (unsigned int)v;
                        int digits = 1;
                        while (u >= 10u) {
                            u /= 10u;
                            ++digits;
                        }
                        sum += digits;
                    }
                    ++cc;
                }
                ++rr;
            }
            output[r * cols + c] = sum;
            ++c;
        }
        ++r;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_neighbor_digit_counts(const int *input, int rows, int cols, int *output)
{
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }
    void *malloc(size_t);
    void free(void *);

    size_t total = (size_t)rows * (size_t)cols;
    int *digits = (int *)malloc(total * sizeof(int));
    if (!digits) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int sum = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            int v = input[rr * cols + cc];
                            uint32_t u = (v < 0) ? (uint32_t)(-(v + 1)) + 1u : (uint32_t)v;
                            int d = 1;
                            while (u >= 10u) {
                                u /= 10u;
                                ++d;
                            }
                            sum += d;
                        }
                        ++cc;
                    }
                    ++rr;
                }
                output[r * cols + c] = sum;
                ++c;
            }
            ++r;
        }
        return;
    }

    for (int i = 0; i < rows * cols; ++i) {
        int v = input[i];
        uint32_t u = (v < 0) ? (uint32_t)(-(v + 1)) + 1u : (uint32_t)v;
        int d = 1;
        while (u >= 10u) {
            u /= 10u;
            ++d;
        }
        digits[i] = d;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                continue;
            }
            int sum = 0;
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += digits[rr * cols + cc];
                }
            }
            output[r * cols + c] = sum;
        }
    }

    if (rows > 2 && cols > 2) {
        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                const int32_t *up_l = (const int32_t *)&digits[(r - 1) * cols + (c - 1)];
                const int32_t *up_m = (const int32_t *)&digits[(r - 1) * cols + c];
                const int32_t *up_r = (const int32_t *)&digits[(r - 1) * cols + (c + 1)];
                const int32_t *md_l = (const int32_t *)&digits[r * cols + (c - 1)];
                const int32_t *md_m = (const int32_t *)&digits[r * cols + c];
                const int32_t *md_r = (const int32_t *)&digits[r * cols + (c + 1)];
                const int32_t *dn_l = (const int32_t *)&digits[(r + 1) * cols + (c - 1)];
                const int32_t *dn_m = (const int32_t *)&digits[(r + 1) * cols + c];
                const int32_t *dn_r = (const int32_t *)&digits[(r + 1) * cols + (c + 1)];

                vint32m1_t v_up_l = __riscv_vle32_v_i32m1(up_l, vl);
                vint32m1_t v_up_m = __riscv_vle32_v_i32m1(up_m, vl);
                vint32m1_t v_up_r = __riscv_vle32_v_i32m1(up_r, vl);
                vint32m1_t v_md_l = __riscv_vle32_v_i32m1(md_l, vl);
                vint32m1_t v_md_m = __riscv_vle32_v_i32m1(md_m, vl);
                vint32m1_t v_md_r = __riscv_vle32_v_i32m1(md_r, vl);
                vint32m1_t v_dn_l = __riscv_vle32_v_i32m1(dn_l, vl);
                vint32m1_t v_dn_m = __riscv_vle32_v_i32m1(dn_m, vl);
                vint32m1_t v_dn_r = __riscv_vle32_v_i32m1(dn_r, vl);

                vint32m1_t s0 = __riscv_vadd_vv_i32m1(v_up_l, v_up_m, vl);
                s0 = __riscv_vadd_vv_i32m1(s0, v_up_r, vl);

                vint32m1_t s1 = __riscv_vadd_vv_i32m1(v_md_l, v_md_m, vl);
                s1 = __riscv_vadd_vv_i32m1(s1, v_md_r, vl);

                vint32m1_t s2 = __riscv_vadd_vv_i32m1(v_dn_l, v_dn_m, vl);
                s2 = __riscv_vadd_vv_i32m1(s2, v_dn_r, vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, s2, vl);

                __riscv_vse32_v_i32m1((int32_t *)&output[r * cols + c], sum, vl);
                c += (int)vl;
            }
        }
    }

    free(digits);
}
