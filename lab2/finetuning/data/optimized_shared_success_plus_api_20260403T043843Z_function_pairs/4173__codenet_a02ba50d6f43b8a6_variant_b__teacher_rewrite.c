/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4173
 * Dataset record id: teacher::codenet_a02ba50d6f43b8a6_variant_b::grounded_direct_v1
 * sample_id: codenet_a02ba50d6f43b8a6_variant_b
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
void neighborhood_product3x3(const int *input, long long *output, int rows, int cols) {
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long product = 1;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int v = input[rr * cols + cc];
                    int factor = (v >= 0) ? (v + 1) : 1;
                    product *= (long long)factor;
                }
            }

            output[r * cols + c] = product;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_product3x3(const int *input, long long *output, int rows, int cols)
{
    if (!input || !output || rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                long long product = 1;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int v = input[rr * cols + cc];
                        int factor = (v >= 0) ? (v + 1) : 1;
                        product *= (long long)factor;
                    }
                }
                output[r * cols + c] = product;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        long long product = 1;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                int v = input[rr * cols + cc];
                int factor = (v >= 0) ? (v + 1) : 1;
                product *= (long long)factor;
            }
        }
        output[c] = product;
    }

    int64_t rowbuf0[cols];
    int64_t rowbuf1[cols];
    int64_t rowbuf2[cols];
    int64_t *prev = rowbuf0;
    int64_t *curr = rowbuf1;
    int64_t *next = rowbuf2;

    {
        int c = 0;
        const int *row0 = input;
        const int *row1 = input + cols;
        const int *row2 = input + 2 * cols;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c), vl);

            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

            vbool32_t m0 = __riscv_vmsge_vx_i32m1_b32(v0, 0, vl);
            vbool32_t m1 = __riscv_vmsge_vx_i32m1_b32(v1, 0, vl);
            vbool32_t m2 = __riscv_vmsge_vx_i32m1_b32(v2, 0, vl);

            vint32m1_t f0 = __riscv_vmerge_vvm_i32m1(vone, __riscv_vadd_vx_i32m1(v0, 1, vl), m0, vl);
            vint32m1_t f1 = __riscv_vmerge_vvm_i32m1(vone, __riscv_vadd_vx_i32m1(v1, 1, vl), m1, vl);
            vint32m1_t f2 = __riscv_vmerge_vvm_i32m1(vone, __riscv_vadd_vx_i32m1(v2, 1, vl), m2, vl);

            __riscv_vse64_v_i64m2(prev + c, __riscv_vsext_vf2_i64m2(f0, vl), vl);
            __riscv_vse64_v_i64m2(curr + c, __riscv_vsext_vf2_i64m2(f1, vl), vl);
            __riscv_vse64_v_i64m2(next + c, __riscv_vsext_vf2_i64m2(f2, vl), vl);

            c += (int)vl;
        }
    }

    for (int r = 1; r <= rows - 2; ++r) {
        {
            long long product = 1;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = input[rr * cols + cc];
                    int factor = (v >= 0) ? (v + 1) : 1;
                    product *= (long long)factor;
                }
            }
            output[r * cols] = product;
        }

        int c = 1;
        int rem = cols - 2;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)rem);

            vint64m1_t p0 = __riscv_vle64_v_i64m1(prev + (c - 1), vl);
            vint64m1_t p1 = __riscv_vle64_v_i64m1(prev + c, vl);
            vint64m1_t p2 = __riscv_vle64_v_i64m1(prev + (c + 1), vl);

            vint64m1_t q0 = __riscv_vle64_v_i64m1(curr + (c - 1), vl);
            vint64m1_t q1 = __riscv_vle64_v_i64m1(curr + c, vl);
            vint64m1_t q2 = __riscv_vle64_v_i64m1(curr + (c + 1), vl);

            vint64m1_t n0 = __riscv_vle64_v_i64m1(next + (c - 1), vl);
            vint64m1_t n1 = __riscv_vle64_v_i64m1(next + c, vl);
            vint64m1_t n2 = __riscv_vle64_v_i64m1(next + (c + 1), vl);

            vint64m1_t prod = __riscv_vmul_vv_i64m1(p0, p1, vl);
            prod = __riscv_vmul_vv_i64m1(prod, p2, vl);
            prod = __riscv_vmul_vv_i64m1(prod, q0, vl);
            prod = __riscv_vmul_vv_i64m1(prod, q1, vl);
            prod = __riscv_vmul_vv_i64m1(prod, q2, vl);
            prod = __riscv_vmul_vv_i64m1(prod, n0, vl);
            prod = __riscv_vmul_vv_i64m1(prod, n1, vl);
            prod = __riscv_vmul_vv_i64m1(prod, n2, vl);

            __riscv_vse64_v_i64m1((int64_t *)(output + r * cols + c), prod, vl);

            c += (int)vl;
            rem -= (int)vl;
        }

        {
            long long product = 1;
            int col = cols - 1;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = col + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = input[rr * cols + cc];
                    int factor = (v >= 0) ? (v + 1) : 1;
                    product *= (long long)factor;
                }
            }
            output[r * cols + col] = product;
        }

        if (r + 1 < rows - 1) {
            int64_t *tmp = prev;
            prev = curr;
            curr = next;
            next = tmp;
            int src_row = r + 2;
            const int *src = input + src_row * cols;
            int k = 0;
            while (k < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - k));
                vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(src + k), vl);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t mpos = __riscv_vmsge_vx_i32m1_b32(vv, 0, vl);
                vint32m1_t vf = __riscv_vmerge_vvm_i32m1(vone, __riscv_vadd_vx_i32m1(vv, 1, vl), mpos, vl);
                __riscv_vse64_v_i64m2(next + k, __riscv_vsext_vf2_i64m2(vf, vl), vl);
                k += (int)vl;
            }
        }
    }

    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            long long product = 1;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int v = input[rr * cols + cc];
                    int factor = (v >= 0) ? (v + 1) : 1;
                    product *= (long long)factor;
                }
            }
            output[r * cols + c] = product;
        }
    }
}
