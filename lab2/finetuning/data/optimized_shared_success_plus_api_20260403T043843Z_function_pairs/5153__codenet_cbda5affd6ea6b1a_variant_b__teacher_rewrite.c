/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5153
 * Dataset record id: teacher::codenet_cbda5affd6ea6b1a_variant_b::grounded_direct_v1
 * sample_id: codenet_cbda5affd6ea6b1a_variant_b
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
int smooth_gcd_block(const int *a, const int *b, int *out, int rows, int cols, int stride) {
    if (!a || !b || !out || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int bi = 0;
    int total = 0;

    while (bi < rows) {
        int bj = 0;
        int i_end = bi + 2;
        if (i_end > rows) {
            i_end = rows;
        }

        while (bj < cols) {
            int j_end = bj + 2;
            if (j_end > cols) {
                j_end = cols;
            }

            int i = bi;
            while (i < i_end) {
                int j = bj;
                while (j < j_end) {
                    int idx = i * stride + j;
                    int x = a[idx];
                    int y = b[idx];

                    if (i > 0) {
                        y += b[(i - 1) * stride + j];
                    }
                    if (j > 0) {
                        x += a[i * stride + (j - 1)];
                    }

                    if (x < 0) {
                        x = -x;
                    }
                    if (y < 0) {
                        y = -y;
                    }

                    int g;
                    if (x == 0) {
                        g = y;
                    } else if (y == 0) {
                        g = x;
                    } else {
                        while (x != y) {
                            if (x > y) {
                                x -= y;
                            } else {
                                y -= x;
                            }
                        }
                        g = x;
                    }

                    out[idx] = g;
                    total += g;
                    j++;
                }
                i++;
            }

            bj += 2;
        }

        bi += 2;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_gcd_block(const int *a, const int *b, int *out, int rows, int cols, int stride)
{
    if (!a || !b || !out || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int scalar_total = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < rows; ++i) {
        const int *a_row = a + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int *b_row = b + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int *b_prev_row =
            (i > 0) ? (b + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride) : (const int *)0;
        int *out_row = out + (ptrdiff_t)i * (ptrdiff_t)stride;

        {
            int x = a_row[0];
            int y = b_row[0];
            if (i > 0) y += b_prev_row[0];
            if (x < 0) x = -x;
            if (y < 0) y = -y;

            int g;
            if (x == 0) {
                g = y;
            } else if (y == 0) {
                g = x;
            } else {
                int a0 = x;
                int b0 = y;
                while (b0 != 0) {
                    int t = a0 % b0;
                    a0 = b0;
                    b0 = t;
                }
                g = a0;
            }

            out_row[0] = g;
            scalar_total += g;
        }

        int j = 1;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));

            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a_row + j), vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(a_row + (j - 1)), vl);
            vint32m1_t vx = __riscv_vadd_vv_i32m1(va, vleft, vl);

            vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(b_row + j), vl);
            if (i > 0) {
                vint32m1_t vyp = __riscv_vle32_v_i32m1((const int32_t *)(b_prev_row + j), vl);
                vy = __riscv_vadd_vv_i32m1(vy, vyp, vl);
            }

            {
                vint32m1_t vx_neg = __riscv_vrsub_vx_i32m1(vx, 0, vl);
                vx = __riscv_vmax_vv_i32m1(vx, vx_neg, vl);
                vint32m1_t vy_neg = __riscv_vrsub_vx_i32m1(vy, 0, vl);
                vy = __riscv_vmax_vv_i32m1(vy, vy_neg, vl);
            }

            vint32m1_t x = vx;
            vint32m1_t y = vy;

            vbool32_t mask_active = __riscv_vmsne_vv_i32m1_b32(x, y, vl);
            vbool32_t mask_xnz = __riscv_vmsne_vx_i32m1_b32(x, 0, vl);
            vbool32_t mask_ynz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
            mask_active = __riscv_vmand_mm_b32(mask_active, mask_xnz, vl);
            mask_active = __riscv_vmand_mm_b32(mask_active, mask_ynz, vl);

            while (__riscv_vcpop_m_b32(mask_active, vl) != 0) {
                vint32m1_t x0 = x;
                vint32m1_t y0 = y;

                vbool32_t mask_gt = __riscv_vmslt_vv_i32m1_b32(y0, x0, vl);
                vbool32_t mask_lt = __riscv_vmslt_vv_i32m1_b32(x0, y0, vl);
                mask_gt = __riscv_vmand_mm_b32(mask_gt, mask_active, vl);
                mask_lt = __riscv_vmand_mm_b32(mask_lt, mask_active, vl);

                x = __riscv_vsub_vv_i32m1_m(mask_gt, x0, y0, vl);
                y = __riscv_vsub_vv_i32m1_m(mask_lt, y0, x0, vl);

                mask_active = __riscv_vmsne_vv_i32m1_b32(x, y, vl);
                mask_xnz = __riscv_vmsne_vx_i32m1_b32(x, 0, vl);
                mask_ynz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
                mask_active = __riscv_vmand_mm_b32(mask_active, mask_xnz, vl);
                mask_active = __riscv_vmand_mm_b32(mask_active, mask_ynz, vl);
            }

            vint32m1_t gcd = x;
            vbool32_t mask_x0 = __riscv_vmseq_vx_i32m1_b32(x, 0, vl);
            gcd = __riscv_vadd_vv_i32m1_m(mask_x0, gcd, y, vl);

            __riscv_vse32_v_i32m1((int32_t *)(out_row + j), gcd, vl);
            vtotal = __riscv_vadd_vv_i32m1(vtotal, gcd, vl);

            j += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    int32_t red_buf[1];
    __riscv_vse32_v_i32m1(red_buf, vsum, 1);
    return scalar_total + (int)red_buf[0];
}
