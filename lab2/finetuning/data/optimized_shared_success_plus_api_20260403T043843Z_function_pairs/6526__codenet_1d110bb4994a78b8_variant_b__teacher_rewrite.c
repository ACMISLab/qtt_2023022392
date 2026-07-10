/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6526
 * Dataset record id: teacher::codenet_1d110bb4994a78b8_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1d110bb4994a78b8_variant_b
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
void neighborhood_gcd_average(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride) {
    int r = 0;

    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int src_idx = r * src_stride + c;
            int dst_idx = r * dst_stride + c;

            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[dst_idx] = src[src_idx];
            } else {
                int center = src[src_idx];
                int acc = 0;
                int count = 0;
                int dr = -1;

                if (center < 0) {
                    center = -center;
                }

                while (dr <= 1) {
                    int dc = -1;
                    while (dc <= 1) {
                        if (dr != 0 || dc != 0) {
                            int neighbor = src[(r + dr) * src_stride + (c + dc)];
                            int a = center;
                            int b = neighbor < 0 ? -neighbor : neighbor;

                            if (a == 0) {
                                acc += b;
                            } else if (b == 0) {
                                acc += a;
                            } else {
                                while (b != 0) {
                                    int rem = a % b;
                                    a = b;
                                    b = rem;
                                }
                                acc += a;
                            }
                            count++;
                        }
                        dc++;
                    }
                    dr++;
                }

                dst[dst_idx] = (count > 0) ? (acc / count) : 0;
            }

            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_gcd_average(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int *src_row = src + (ptrdiff_t)r * src_stride;
        int *dst_row = dst + (ptrdiff_t)r * dst_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(src_row + c, vl);
            __riscv_vse32_v_i32m1(dst_row + c, v, vl);
            c += (int)vl;
        }
    }

    if (rows <= 2 || cols <= 2) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_m1 = src + (ptrdiff_t)(r - 1) * src_stride;
        const int *row_0 = src + (ptrdiff_t)r * src_stride;
        const int *row_p1 = src + (ptrdiff_t)(r + 1) * src_stride;
        int *dst_row = dst + (ptrdiff_t)r * dst_stride;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v_center = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vbool32_t m_center_neg = __riscv_vmslt_vx_i32m1_b32(v_center, 0, vl);
            vint32m1_t v_center_abs = __riscv_vmerge_vvm_i32m1(v_center, __riscv_vneg_v_i32m1(v_center, vl), m_center_neg, vl);

            vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);

            const int *nptrs[8] = {
                row_m1 + c - 1,
                row_m1 + c,
                row_m1 + c + 1,
                row_0 + c - 1,
                row_0 + c + 1,
                row_p1 + c - 1,
                row_p1 + c,
                row_p1 + c + 1,
            };

            for (int n = 0; n < 8; ++n) {
                vint32m1_t v_nb = __riscv_vle32_v_i32m1(nptrs[n], vl);
                vbool32_t m_nb_neg = __riscv_vmslt_vx_i32m1_b32(v_nb, 0, vl);
                vint32m1_t v_b = __riscv_vmerge_vvm_i32m1(v_nb, __riscv_vneg_v_i32m1(v_nb, vl), m_nb_neg, vl);
                vint32m1_t v_a = v_center_abs;

                vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(v_b, 0, vl);
                for (int iter = 0; iter < 64; ++iter) {
                    vint32m1_t v_rem = __riscv_vrem_vv_i32m1(v_a, v_b, vl);
                    v_a = __riscv_vmerge_vvm_i32m1(v_a, v_b, m_active, vl);
                    v_b = __riscv_vmerge_vvm_i32m1(v_b, v_rem, m_active, vl);
                    m_active = __riscv_vmsne_vx_i32m1_b32(v_b, 0, vl);
                }

                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_a, vl);
            }

            vint32m1_t v_avg = __riscv_vsra_vx_i32m1(v_sum, 3, vl);
            __riscv_vse32_v_i32m1(dst_row + c, v_avg, vl);
            c += (int)vl;
        }
    }
}
