/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2421
 * Dataset record id: teacher::codenet_57ba1b9855c8f6e8_variant_b::grounded_direct_v1
 * sample_id: codenet_57ba1b9855c8f6e8_variant_b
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
int neighborhood_gcd_reduce(const int *src, int rows, int cols, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int g = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int v = src[rr * cols + cc];
                        if (v < 0) {
                            v = -v;
                        }

                        if (g == 0) {
                            g = v;
                        } else if (v != 0) {
                            int a = g;
                            int b = v;
                            int rem = a % b;
                            while (rem != 0) {
                                a = b;
                                b = rem;
                                rem = a % b;
                            }
                            g = b;
                        }
                    }
                    cc++;
                }
                rr++;
            }

            dst[r * cols + c] = g;
            c++;
        }
        r++;
    }

    return rows * cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_gcd_reduce(const int *src, int rows, int cols, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int g = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            int v = src[rr * cols + cc];
                            if (v < 0) {
                                v = -v;
                            }
                            if (g == 0) {
                                g = v;
                            } else if (v != 0) {
                                int a = g;
                                int b = v;
                                int rem = a % b;
                                while (rem != 0) {
                                    a = b;
                                    b = rem;
                                    rem = a % b;
                                }
                                g = b;
                            }
                        }
                    }
                }
                dst[r * cols + c] = g;
            }
            continue;
        }

        {
            int c = 0;
            int g = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        int v = src[rr * cols + cc];
                        if (v < 0) {
                            v = -v;
                        }
                        if (g == 0) {
                            g = v;
                        } else if (v != 0) {
                            int a = g;
                            int b = v;
                            int rem = a % b;
                            while (rem != 0) {
                                a = b;
                                b = rem;
                                rem = a % b;
                            }
                            g = b;
                        }
                    }
                }
            }
            dst[r * cols + c] = g;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            const int *row0 = src + (r - 1) * cols;
            const int *row1 = src + r * cols;
            const int *row2 = src + (r + 1) * cols;

            const int *row_ptrs[3] = {row0, row1, row2};

            vint32m1_t g = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

            for (int dr = 0; dr < 3; ++dr) {
                const int *rowp = row_ptrs[dr] + c;
                for (int dc = -1; dc <= 1; ++dc) {
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(rowp + dc), vl);
                    vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
                    vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
                    v = __riscv_vmerge_vvm_i32m1(v, vneg, mneg, vl);

                    vint32m1_t a = g;
                    vint32m1_t b = v;
                    for (int iter = 0; iter < 64; ++iter) {
                        vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
                        vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(b, 0, vl);
                        vint32m1_t b_safe = __riscv_vmerge_vvm_i32m1(b, vone, mz, vl);
                        vint32m1_t rem = __riscv_vrem_vv_i32m1(a, b_safe, vl);
                        a = __riscv_vmerge_vvm_i32m1(a, b, mb, vl);
                        b = __riscv_vmerge_vvm_i32m1(b, rem, mb, vl);
                    }
                    g = a;
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(dst + r * cols + c), g, vl);
            c += (int)vl;
        }

        {
            int cc = cols - 1;
            int g = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int ccc = cc - 1; ccc <= cc + 1; ++ccc) {
                    if (rr >= 0 && rr < rows && ccc >= 0 && ccc < cols) {
                        int v = src[rr * cols + ccc];
                        if (v < 0) {
                            v = -v;
                        }
                        if (g == 0) {
                            g = v;
                        } else if (v != 0) {
                            int a = g;
                            int b = v;
                            int rem = a % b;
                            while (rem != 0) {
                                a = b;
                                b = rem;
                                rem = a % b;
                            }
                            g = b;
                        }
                    }
                }
            }
            dst[r * cols + cc] = g;
        }
    }

    return rows * cols;
}
