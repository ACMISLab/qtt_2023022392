/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3634
 * Dataset record id: teacher::codenet_8b76bb5a8f22a0de_variant_b::grounded_direct_v1
 * sample_id: codenet_8b76bb5a8f22a0de_variant_b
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
void count_active_neighborhoods(const unsigned char *flags, int rows, int cols, int radius, int *integral, int *out) {
    if (!flags || !integral || !out || rows <= 0 || cols <= 0) {
        return;
    }
    if (radius < 0) {
        radius = 0;
    }

    for (int r = 0; r < rows; ++r) {
        int row_acc = 0;
        int row_base = r * cols;
        int up_base = row_base - cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            row_acc += flags[idx] ? 1 : 0;
            integral[idx] = row_acc + (r > 0 ? integral[up_base + c] : 0);
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int a = integral[r1 * cols + c1];
            int b = (r0 > 0) ? integral[(r0 - 1) * cols + c1] : 0;
            int d = (c0 > 0) ? integral[r1 * cols + (c0 - 1)] : 0;
            int e = (r0 > 0 && c0 > 0) ? integral[(r0 - 1) * cols + (c0 - 1)] : 0;
            out[r * cols + c] = a - b - d + e;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void count_active_neighborhoods(const unsigned char *flags, int rows, int cols, int radius, int *integral, int *out) {
    if (!flags || !integral || !out || rows <= 0 || cols <= 0) {
        return;
    }
    if (radius < 0) {
        radius = 0;
    }

    for (int r = 0; r < rows; ++r) {
        int row_acc = 0;
        int row_base = r * cols;
        int up_base = row_base - cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            row_acc += flags[idx] ? 1 : 0;
            integral[idx] = row_acc + (r > 0 ? integral[up_base + c] : 0);
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        int row_base = r * cols;
        int r1_base = r1 * cols;
        int rm1_base = (r0 > 0) ? (r0 - 1) * cols : 0;

        int vec_start = radius + 1;
        if (vec_start < 0) vec_start = 0;
        if (vec_start > cols) vec_start = cols;
        int vec_end = cols - radius;
        if (vec_end < 0) vec_end = 0;
        if (vec_end > cols) vec_end = cols;

        for (int c = 0; c < vec_start; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int a = integral[r1_base + c1];
            int b = (r0 > 0) ? integral[rm1_base + c1] : 0;
            int d = (c0 > 0) ? integral[r1_base + (c0 - 1)] : 0;
            int e = (r0 > 0 && c0 > 0) ? integral[rm1_base + (c0 - 1)] : 0;
            out[row_base + c] = a - b - d + e;
        }

        if (vec_start < vec_end) {
            int c = vec_start;
            while (c < vec_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                const int *a_ptr = integral + r1_base + (c + radius);
                const int *d_ptr = integral + r1_base + (c - radius - 1);
                int *o_ptr = out + row_base + c;

                vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)a_ptr, vl);
                vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)d_ptr, vl);
                vint32m1_t vres = __riscv_vsub_vv_i32m1(va, vd, vl);

                if (r0 > 0) {
                    const int *b_ptr = integral + rm1_base + (c + radius);
                    const int *e_ptr = integral + rm1_base + (c - radius - 1);
                    vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)b_ptr, vl);
                    vint32m1_t ve = __riscv_vle32_v_i32m1((const int32_t *)e_ptr, vl);
                    vres = __riscv_vsub_vv_i32m1(vres, vb, vl);
                    vres = __riscv_vadd_vv_i32m1(vres, ve, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)o_ptr, vres, vl);
                c += (int)vl;
            }
        }

        for (int c = vec_end; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int a = integral[r1_base + c1];
            int b = (r0 > 0) ? integral[rm1_base + c1] : 0;
            int d = (c0 > 0) ? integral[r1_base + (c0 - 1)] : 0;
            int e = (r0 > 0 && c0 > 0) ? integral[rm1_base + (c0 - 1)] : 0;
            out[row_base + c] = a - b - d + e;
        }
    }
}
