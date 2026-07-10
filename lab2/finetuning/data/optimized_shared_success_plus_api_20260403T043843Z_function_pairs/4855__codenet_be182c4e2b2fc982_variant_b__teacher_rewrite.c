/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4855
 * Dataset record id: teacher::codenet_be182c4e2b2fc982_variant_b::grounded_direct_v1
 * sample_id: codenet_be182c4e2b2fc982_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void matrix_stack_neighborhood_transform(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int stop_val)
{
    int r;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    r = 0;
    while (r < rows) {
        int stack_vals[cols];
        int stack_size = 0;
        int c = 0;
        int write = 0;

        while (c < cols && src[r][c] != stop_val) {
            stack_vals[stack_size] = src[r][c];
            stack_size++;
            c++;
        }

        while (stack_size > 0) {
            int v = stack_vals[stack_size - 1];
            int acc = v;
            stack_size--;

            if (r > 0) {
                acc += dst[r - 1][write];
            }
            if (write > 0) {
                acc += dst[r][write - 1];
            }

            dst[r][write] = acc;
            write++;
        }

        if (c < cols) {
            dst[r][write] = stop_val;
            write++;
            c++;
        }

        while (c < cols) {
            int left = (write > 0) ? dst[r][write - 1] : 0;
            int up = (r > 0) ? dst[r - 1][write] : 0;
            dst[r][write] = src[r][c] + left - up;
            c++;
            write++;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_stack_neighborhood_transform(int rows, int cols, const int src[rows][cols], int dst[rows][cols], int stop_val)
{
    int r;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    r = 0;
    while (r < rows) {
        int stack_vals[cols];
        int stack_size = 0;
        int c = 0;
        int write = 0;

        while (c < cols && src[r][c] != stop_val) {
            stack_vals[stack_size] = src[r][c];
            stack_size++;
            c++;
        }

        while (stack_size > 0) {
            int v = stack_vals[stack_size - 1];
            int acc = v;
            stack_size--;

            if (r > 0) {
                acc += dst[r - 1][write];
            }
            if (write > 0) {
                acc += dst[r][write - 1];
            }

            dst[r][write] = acc;
            write++;
        }

        if (c < cols) {
            dst[r][write] = stop_val;
            write++;
            c++;
        }

        if (c < cols) {
            int prev = (write > 0) ? dst[r][write - 1] : 0;

            if (r > 0) {
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c], vl);
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)&dst[r - 1][write], vl);
                    vint32m1_t vsum = __riscv_vsub_vv_i32m1(vsrc, vup, vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                    for (size_t shift = 1; shift < vl; shift <<= 1) {
                        vint32m1_t vtmp = __riscv_vslideup_vx_i32m1(vzero, vsum, shift, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
                    }

                    vsum = __riscv_vadd_vx_i32m1(vsum, (int32_t)prev, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&dst[r][write], vsum, vl);
                    prev = dst[r][write + (int)vl - 1];

                    c += (int)vl;
                    write += (int)vl;
                }
            } else {
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)&src[r][c], vl);
                    vint32m1_t vsum = vsrc;
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                    for (size_t shift = 1; shift < vl; shift <<= 1) {
                        vint32m1_t vtmp = __riscv_vslideup_vx_i32m1(vzero, vsum, shift, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vtmp, vl);
                    }

                    vsum = __riscv_vadd_vx_i32m1(vsum, (int32_t)prev, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&dst[r][write], vsum, vl);
                    prev = dst[r][write + (int)vl - 1];

                    c += (int)vl;
                    write += (int)vl;
                }
            }
        }

        r++;
    }
}
