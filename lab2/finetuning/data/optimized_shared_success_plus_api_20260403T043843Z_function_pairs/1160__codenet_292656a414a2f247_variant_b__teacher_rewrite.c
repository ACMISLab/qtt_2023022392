/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1160
 * Dataset record id: teacher::codenet_292656a414a2f247_variant_b::grounded_direct_v1
 * sample_id: codenet_292656a414a2f247_variant_b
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
int score_matrix_neighborhoods(const int *src, int rows, int cols, int budget, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_patterns = 0;
    for (int i = 0; i < rows * cols; ++i) {
        dst[i] = 0;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 0; r <= rows - 3; ++r) {
        for (int c = 0; c <= cols - 3; ++c) {
            int block_sum = 0;
            int local_count = 0;

            for (int a = 0; a < 10 && a <= budget; ++a) {
                if (budget - a > 27) {
                    continue;
                }

                int ar = r + (a % 3);
                int ac = c + ((a * 2 + 1) % 3);
                int va = src[ar * cols + ac];

                for (int b = 0; b < 10 && a + b <= budget; ++b) {
                    if (budget - a - b > 18) {
                        continue;
                    }

                    int br = r + ((b + 1) % 3);
                    int bc = c + ((b * 2) % 3);
                    int vb = src[br * cols + bc];

                    for (int d = 0; d < 10 && a + b + d <= budget; ++d) {
                        if (budget - a - b - d > 9) {
                            continue;
                        }

                        int dr = r + ((d * 2 + 2) % 3);
                        int dc = c + (d % 3);
                        int vd = src[dr * cols + dc];

                        block_sum += (va + vb + vd) - (va > vd ? vd : va);
                        local_count++;
                    }
                }
            }

            dst[r * cols + c] = block_sum;
            total_patterns += local_count;
        }
    }

    return total_patterns;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_matrix_neighborhoods(const int *src, int rows, int cols, int budget, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total_elems = rows * cols;
    int idx = 0;
    while (idx < total_elems) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_elems - idx));
        __riscv_vse32_v_i32m1(dst + idx, __riscv_vmv_v_x_i32m1(0, vl), vl);
        idx += (int)vl;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int local_count_total = 0;
    for (int a = 0; a < 10 && a <= budget; ++a) {
        if (budget - a > 27) {
            continue;
        }
        for (int b = 0; b < 10 && a + b <= budget; ++b) {
            if (budget - a - b > 18) {
                continue;
            }
            for (int d = 0; d < 10 && a + b + d <= budget; ++d) {
                if (budget - a - b - d > 9) {
                    continue;
                }
                local_count_total++;
            }
        }
    }

    int r_limit = rows - 2;
    int c_limit = cols - 2;
    int total_patterns = local_count_total * r_limit * c_limit;

    for (int r = 0; r < r_limit; ++r) {
        const int *row0 = src + (ptrdiff_t)r * (ptrdiff_t)cols;
        const int *row1 = row0 + cols;
        const int *row2 = row1 + cols;
        const int *rowsrc[3] = {row0, row1, row2};
        int *dst_row = dst + (ptrdiff_t)r * (ptrdiff_t)cols;

        int c = 0;
        while (c < c_limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c_limit - c));
            vint32m1_t vblock = __riscv_vmv_v_x_i32m1(0, vl);

            for (int a = 0; a < 10 && a <= budget; ++a) {
                if (budget - a > 27) {
                    continue;
                }

                int ac_off = (a * 2 + 1) % 3;
                const int32_t *pa = (const int32_t *)(rowsrc[a % 3] + c + ac_off);
                vint32m1_t vva = __riscv_vle32_v_i32m1(pa, vl);

                for (int b = 0; b < 10 && a + b <= budget; ++b) {
                    if (budget - a - b > 18) {
                        continue;
                    }

                    int bc_off = (b * 2) % 3;
                    const int32_t *pb = (const int32_t *)(rowsrc[(b + 1) % 3] + c + bc_off);
                    vint32m1_t vvb = __riscv_vle32_v_i32m1(pb, vl);

                    for (int d = 0; d < 10 && a + b + d <= budget; ++d) {
                        if (budget - a - b - d > 9) {
                            continue;
                        }

                        int dc_off = d % 3;
                        const int32_t *pd = (const int32_t *)(rowsrc[(d * 2 + 2) % 3] + c + dc_off);
                        vint32m1_t vvd = __riscv_vle32_v_i32m1(pd, vl);

                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vva, vvb, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vvd, vl);
                        vint32m1_t vmin_ad = __riscv_vmin_vv_i32m1(vva, vvd, vl);
                        vint32m1_t vterm = __riscv_vsub_vv_i32m1(vsum, vmin_ad, vl);
                        vblock = __riscv_vadd_vv_i32m1(vblock, vterm, vl);
                    }
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vblock, vl);

            c += (int)vl;
        }
    }

    return total_patterns;
}
