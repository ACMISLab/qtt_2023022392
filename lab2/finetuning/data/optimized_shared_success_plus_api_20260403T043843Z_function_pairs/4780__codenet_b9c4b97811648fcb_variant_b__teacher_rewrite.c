/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4780
 * Dataset record id: teacher::codenet_b9c4b97811648fcb_variant_b::grounded_direct_v1
 * sample_id: codenet_b9c4b97811648fcb_variant_b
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
int dyadic_prefix_accumulate(const int *matrix, int rows, int cols, int bottom, int right) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (bottom < 0 || right < 0) {
        return 0;
    }
    if (bottom >= rows) {
        bottom = rows - 1;
    }
    if (right >= cols) {
        right = cols - 1;
    }

    int total = 0;
    int r = bottom;
    while (r >= 0) {
        unsigned int ur = (unsigned int)(r + 1);
        unsigned int row_block = ur & (0u - ur);
        int row_start = r - (int)row_block + 1;

        int rr = row_start;
        while (rr <= r) {
            const int *row_ptr = matrix + rr * cols;
            int c = right;

            while (c >= 0) {
                unsigned int uc = (unsigned int)(c + 1);
                unsigned int col_block = uc & (0u - uc);
                int col_start = c - (int)col_block + 1;

                int cc = col_start;
                while (cc <= c) {
                    total += row_ptr[cc];
                    cc++;
                }
                c = col_start - 1;
            }
            rr++;
        }
        r = row_start - 1;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dyadic_prefix_accumulate(const int *matrix, int rows, int cols, int bottom, int right)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (bottom < 0 || right < 0) {
        return 0;
    }
    if (bottom >= rows) {
        bottom = rows - 1;
    }
    if (right >= cols) {
        right = cols - 1;
    }

    int width = right + 1;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    for (int rr = 0; rr <= bottom; ++rr) {
        const int *row_ptr = matrix + rr * cols;

        for (int c = 0; c < width; c += (int)vlmax) {
            int rem = width - c;
            vbool32_t valid;
            if (rem >= (int)vlmax) {
                valid = __riscv_vmset_m_b32(vlmax);
            } else {
                valid = __riscv_vmsltu_vx_u32m1_b32(vidx, (unsigned)rem, vlmax);
            }

            vint32m1_t v = __riscv_vle32_v_i32m1_m(valid, (const int32_t *)(row_ptr + c), vlmax);
            vacc = __riscv_vadd_vv_i32m1_m(valid, vacc, v, vlmax);
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t partial[1];
    __riscv_vse32_v_i32m1(partial, vred, 1);
    int total = (int)partial[0];

    return total;
}
