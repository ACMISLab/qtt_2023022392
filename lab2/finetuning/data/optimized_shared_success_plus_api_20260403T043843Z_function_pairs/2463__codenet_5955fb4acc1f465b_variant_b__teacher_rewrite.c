/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2463
 * Dataset record id: teacher::codenet_5955fb4acc1f465b_variant_b::grounded_direct_v1
 * sample_id: codenet_5955fb4acc1f465b_variant_b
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
int fenwick2d_prefix_sum(const int *tree, int rows, int cols, int row, int col) {
    int total = 0;
    if (tree == 0 || rows <= 1 || cols <= 1) {
        return 0;
    }
    if (row >= rows) {
        row = rows - 1;
    }
    if (col >= cols) {
        col = cols - 1;
    }
    if (row <= 0 || col <= 0) {
        return 0;
    }

    while (row > 0) {
        int c = col;
        const int *base = tree + row * cols;
        while (c > 0) {
            total += base[c];
            c -= c & -c;
        }
        row -= row & -row;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fenwick2d_prefix_sum(const int *tree, int rows, int cols, int row, int col)
{
    if (tree == 0 || rows <= 1 || cols <= 1) {
        return 0;
    }
    if (row >= rows) {
        row = rows - 1;
    }
    if (col >= cols) {
        col = cols - 1;
    }
    if (row <= 0 || col <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vl);
    vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = vzero_i32;

    while (row > 0) {
        int c = col;
        const int *base = tree + row * cols;

        uint32_t offsets[64];
        int n = 0;
        while (c > 0) {
            offsets[n++] = (uint32_t)((unsigned)c * (unsigned)sizeof(int));
            c -= c & -c;
        }

        int i = 0;
        while (i < n) {
            uint32_t remain = (uint32_t)(n - i);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remain, vl);

            vuint32m1_t vindex = __riscv_vle32_v_u32m1_tum(m, vzero_u32, offsets + i, vl);
            vint32m1_t vvals =
                __riscv_vluxei32_v_i32m1_tum(m, vzero_i32, (const int32_t *)base, vindex, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vvals, vl);
            i += (int)vl;
        }

        row -= row & -row;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_i32, vl);
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    int32_t total;
    __riscv_vse32_v_i32m1(&total, vsum, vl1);
    return (int)total;
}
