/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6867
 * Dataset record id: teacher::codenet_6bdd1c143d0728c8_variant_b::grounded_direct_v1
 * sample_id: codenet_6bdd1c143d0728c8_variant_b
 * split: val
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
int accumulate_budgeted_tiles(const int *src, int rows, int cols, int target, int *dst)
{
    static const int off_r[10] = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3};
    static const int off_c[10] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 1};
    int nonzero_tiles = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || target < 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int col = 0; col < cols; ++col) {
            dst[r * cols + col] = 0;
        }
    }

    for (int r = 0; r + 3 < rows; ++r) {
        for (int col = 0; col + 2 < cols; ++col) {
            int acc = 0;

            for (int a = 0; a <= 9; ++a) {
                if (a > target) {
                    break;
                }
                for (int b = a; b <= 9; ++b) {
                    int ab = a + b;
                    if (ab > target) {
                        break;
                    }
                    for (int c = b; c <= 9; ++c) {
                        int abc = ab + c;
                        if (abc > target) {
                            break;
                        }
                        for (int d = c; d <= 9; ++d) {
                            int sum = abc + d;
                            if (sum > target) {
                                break;
                            }
                            if (sum == target) {
                                int i0 = (r + off_r[a]) * cols + (col + off_c[a]);
                                int i1 = (r + off_r[b]) * cols + (col + off_c[b]);
                                int i2 = (r + off_r[c]) * cols + (col + off_c[c]);
                                int i3 = (r + off_r[d]) * cols + (col + off_c[d]);

                                int mix = (src[i0] + src[i3]) - (src[i1] - src[i2]);
                                if (a == b) {
                                    mix -= src[i0];
                                }
                                if (c == d) {
                                    mix += src[i3];
                                }
                                acc += mix;
                            }
                        }
                    }
                }
            }

            dst[r * cols + col] = acc;
            if (acc != 0) {
                ++nonzero_tiles;
            }
        }
    }

    return nonzero_tiles;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_budgeted_tiles(const int *src, int rows, int cols, int target, int *dst)
{
const int off_r[10] = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3};
const int off_c[10] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 1};
    int nonzero_tiles = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || target < 0) {
        return 0;
    }

    {
        size_t total = (size_t)rows * (size_t)cols;
        size_t p = 0;
        while (p < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - p);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst + p, z, vl);
            p += vl;
        }
    }

    if (rows < 4 || cols < 3 || target > 36) {
        return 0;
    }

    int qa[715], qb[715], qc[715], qd[715];
    int combo_count = 0;
    for (int a = 0; a <= 9; ++a) {
        if (a > target) break;
        for (int b = a; b <= 9; ++b) {
            int ab = a + b;
            if (ab > target) break;
            for (int c = b; c <= 9; ++c) {
                int abc = ab + c;
                if (abc > target) break;
                for (int d = c; d <= 9; ++d) {
                    int sum = abc + d;
                    if (sum > target) break;
                    if (sum == target) {
                        qa[combo_count] = a;
                        qb[combo_count] = b;
                        qc[combo_count] = c;
                        qd[combo_count] = d;
                        ++combo_count;
                    }
                }
            }
        }
    }

    if (combo_count == 0) {
        return 0;
    }

    const int valid_cols = cols - 2;
    for (int r = 0; r + 3 < rows; ++r) {
        int col = 0;
        while (col < valid_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(valid_cols - col));
            vint32m1_t acc_v = __riscv_vmv_v_x_i32m1(0, vl);

            for (int t = 0; t < combo_count; ++t) {
                int a = qa[t], b = qb[t], c = qc[t], d = qd[t];

                const int *p0 = src + (r + off_r[a]) * cols + (col + off_c[a]);
                const int *p1 = src + (r + off_r[b]) * cols + (col + off_c[b]);
                const int *p2 = src + (r + off_r[c]) * cols + (col + off_c[c]);
                const int *p3 = src + (r + off_r[d]) * cols + (col + off_c[d]);

                vint32m1_t v0 = __riscv_vle32_v_i32m1(p0, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(p1, vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1(p2, vl);
                vint32m1_t v3 = __riscv_vle32_v_i32m1(p3, vl);

                vint32m1_t mix = __riscv_vadd_vv_i32m1(v0, v3, vl);
                vint32m1_t neg_v1 = __riscv_vmul_vx_i32m1(v1, -1, vl);
                mix = __riscv_vadd_vv_i32m1(mix, neg_v1, vl);
                mix = __riscv_vadd_vv_i32m1(mix, v2, vl);

                if (a == b) {
                    vint32m1_t neg_v0 = __riscv_vmul_vx_i32m1(v0, -1, vl);
                    mix = __riscv_vadd_vv_i32m1(mix, neg_v0, vl);
                }
                if (c == d) {
                    mix = __riscv_vadd_vv_i32m1(mix, v3, vl);
                }

                acc_v = __riscv_vadd_vv_i32m1(acc_v, mix, vl);
            }

            int *outp = dst + r * cols + col;
            __riscv_vse32_v_i32m1(outp, acc_v, vl);

            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(acc_v, 0, vl);
            nonzero_tiles += (int)__riscv_vcpop_m_b32(mnz, vl);

            col += (int)vl;
        }
    }

    return nonzero_tiles;
}
