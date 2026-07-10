/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1746
 * Dataset record id: teacher::codenet_3e91ec7e385fb779_variant_b::grounded_direct_v1
 * sample_id: codenet_3e91ec7e385fb779_variant_b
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
int count_shifted_block_sums(const int *a, int rows, int cols, int stride, int bh, int bw, int s) {
    int c = 0;
    if (!a || rows <= 0 || cols <= 0 || stride < cols || bh <= 0 || bw <= 0) {
        return 0;
    }
    if (bh > rows || bw > cols) {
        return 0;
    }

    for (int r = 0; r + bh <= rows; ++r) {
        for (int m = 0; m + bw <= cols; ++m) {
            int t = 0;
            for (int br = 0; br < bh; ++br) {
                const int *row_ptr = a + (r + br) * stride + m;
                for (int bc = 0; bc < bw; ++bc) {
                    t += row_ptr[bc];
                }
            }

            if (t == s) {
                ++c;
            } else {
                int rolling = t;
                int end = m + 10;
                int max_start = cols - bw + 1;
                if (end > max_start) {
                    end = max_start;
                }

                for (int i = m + 1; i < end; ++i) {
                    for (int br = 0; br < bh; ++br) {
                        const int *row_ptr = a + (r + br) * stride;
                        rolling += row_ptr[i + bw - 1];
                        rolling -= row_ptr[i - 1];
                    }
                    if (rolling == s) {
                        ++c;
                    }
                }
            }
        }
    }

    return c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_shifted_block_sums(const int *a, int rows, int cols, int stride, int bh, int bw, int s)
{
    int c = 0;
    if (!a || rows <= 0 || cols <= 0 || stride < cols || bh <= 0 || bw <= 0) {
        return 0;
    }
    if (bh > rows || bw > cols) {
        return 0;
    }

    const ptrdiff_t row_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int r = 0; r + bh <= rows; ++r) {
        for (int m = 0; m + bw <= cols; ++m) {
            size_t vlmax_w = __riscv_vsetvl_e32m1((size_t)bw);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax_w);

            for (int br = 0; br < bh; ++br) {
                const int *row_ptr = a + (r + br) * stride + m;
                int bc = 0;
                while (bc < bw) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(bw - bc));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + bc, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    bc += (int)vl;
                }
            }

            vint32m1_t vzero_w = __riscv_vmv_v_x_i32m1(0, vlmax_w);
            vint32m1_t vsum_w = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_w, vlmax_w);
            int t = 0;
            __riscv_vse32_v_i32m1(&t, vsum_w, (size_t)1);

            if (t == s) {
                ++c;
            } else {
                int rolling = t;
                int end = m + 10;
                int max_start = cols - bw + 1;
                if (end > max_start) {
                    end = max_start;
                }

                size_t vlmax_h = __riscv_vsetvl_e32m1((size_t)bh);
                vint32m1_t vzero_h = __riscv_vmv_v_x_i32m1(0, vlmax_h);

                for (int i = m + 1; i < end; ++i) {
                    vint32m1_t vacc_d = __riscv_vmv_v_x_i32m1(0, vlmax_h);
                    int br = 0;
                    while (br < bh) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(bh - br));
                        const int *add_base = a + (r + br) * stride + (i + bw - 1);
                        const int *sub_base = a + (r + br) * stride + (i - 1);

                        vint32m1_t v_add = __riscv_vlse32_v_i32m1(add_base, row_byte_stride, vl);
                        vint32m1_t v_sub = __riscv_vlse32_v_i32m1(sub_base, row_byte_stride, vl);
                        vint32m1_t v_diff = __riscv_vsub_vv_i32m1(v_add, v_sub, vl);
                        vacc_d = __riscv_vadd_vv_i32m1(vacc_d, v_diff, vl);
                        br += (int)vl;
                    }

                    vint32m1_t vsum_d = __riscv_vredsum_vs_i32m1_i32m1(vacc_d, vzero_h, vlmax_h);
                    int delta = 0;
                    __riscv_vse32_v_i32m1(&delta, vsum_d, (size_t)1);

                    rolling += delta;
                    if (rolling == s) {
                        ++c;
                    }
                }
            }
        }
    }

    return c;
}
