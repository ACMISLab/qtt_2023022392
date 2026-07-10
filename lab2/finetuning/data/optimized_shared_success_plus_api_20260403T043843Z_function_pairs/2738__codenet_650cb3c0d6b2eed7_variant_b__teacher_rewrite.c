/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2738
 * Dataset record id: teacher::codenet_650cb3c0d6b2eed7_variant_b::grounded_direct_v1
 * sample_id: codenet_650cb3c0d6b2eed7_variant_b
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
int check_monotone_and_compute_block_energy(const int *matrix, int rows, int cols, int *energy) {
    if (!matrix || !energy || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int i = 0; i < rows * cols; ++i) {
        energy[i] = 0;
    }

    int strictly_increasing = 1;

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 1; c < cols; ++c) {
            if (matrix[base + c] <= matrix[base + c - 1]) {
                strictly_increasing = 0;
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        for (int r = 1; r < rows; ++r) {
            if (matrix[r * cols + c] <= matrix[(r - 1) * cols + c]) {
                strictly_increasing = 0;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        return strictly_increasing;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int idx = r * cols + c;
            int block_sum =
                matrix[idx - cols - 1] + matrix[idx - cols] + matrix[idx - cols + 1] +
                matrix[idx - 1] + matrix[idx] + matrix[idx + 1] +
                matrix[idx + cols - 1] + matrix[idx + cols] + matrix[idx + cols + 1];
            int dx = matrix[idx + 1] - matrix[idx - 1];
            int dy = matrix[idx + cols] - matrix[idx - cols];
            energy[idx] = block_sum + dx * dx + dy * dy;
        }
    }

    return strictly_increasing;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_monotone_and_compute_block_energy(const int *matrix, int rows, int cols, int *energy)
{
    if (!matrix || !energy || rows <= 0 || cols <= 0) {
        return 0;
    }

    {
        int total = rows * cols;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(energy + i), vz, vl);
            i += (int)vl;
        }
    }

    int strictly_increasing = 1;

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 1; c < cols; ++c) {
            if (matrix[base + c] <= matrix[base + c - 1]) {
                strictly_increasing = 0;
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        for (int r = 1; r < rows; ++r) {
            if (matrix[r * cols + c] <= matrix[(r - 1) * cols + c]) {
                strictly_increasing = 0;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        return strictly_increasing;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_up = matrix + (r - 1) * cols;
        const int *row_mid = matrix + r * cols;
        const int *row_dn = matrix + (r + 1) * cols;
        int *row_e = energy + r * cols;

        int c = 1;
        int last = cols - 2;
        while (c <= last) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(last - c + 1));

            vint32m1_t up_l  = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c - 1), vl);
            vint32m1_t up_m  = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
            vint32m1_t up_r  = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c + 1), vl);
            vint32m1_t md_l  = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c - 1), vl);
            vint32m1_t md_m  = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c), vl);
            vint32m1_t md_r  = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c + 1), vl);
            vint32m1_t dn_l  = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c - 1), vl);
            vint32m1_t dn_m  = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl);
            vint32m1_t dn_r  = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c + 1), vl);

            vint32m1_t sum0 = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
            sum0 = __riscv_vadd_vv_i32m1(sum0, up_r, vl);

            vint32m1_t sum1 = __riscv_vadd_vv_i32m1(md_l, md_m, vl);
            sum1 = __riscv_vadd_vv_i32m1(sum1, md_r, vl);

            vint32m1_t sum2 = __riscv_vadd_vv_i32m1(dn_l, dn_m, vl);
            sum2 = __riscv_vadd_vv_i32m1(sum2, dn_r, vl);

            vint32m1_t block_sum = __riscv_vadd_vv_i32m1(sum0, sum1, vl);
            block_sum = __riscv_vadd_vv_i32m1(block_sum, sum2, vl);

            vint32m1_t dx = __riscv_vsub_vv_i32m1(md_r, md_l, vl);
            vint32m1_t dy = __riscv_vsub_vv_i32m1(dn_m, up_m, vl);
            vint32m1_t dx2 = __riscv_vmul_vv_i32m1(dx, dx, vl);
            vint32m1_t dy2 = __riscv_vmul_vv_i32m1(dy, dy, vl);

            vint32m1_t e = __riscv_vadd_vv_i32m1(block_sum, dx2, vl);
            e = __riscv_vadd_vv_i32m1(e, dy2, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row_e + c), e, vl);

            c += (int)vl;
        }
    }

    return strictly_increasing;
}
