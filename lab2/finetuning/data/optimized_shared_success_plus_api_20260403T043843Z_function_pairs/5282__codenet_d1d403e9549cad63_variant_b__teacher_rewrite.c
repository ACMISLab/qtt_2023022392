/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5282
 * Dataset record id: teacher::codenet_d1d403e9549cad63_variant_b::grounded_direct_v1
 * sample_id: codenet_d1d403e9549cad63_variant_b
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
void build_neighbor_prefix_map(int rows, int cols, const int *src, int *dst) {
    if (rows <= 0 || cols <= 0 || src == 0 || dst == 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = base + c;
            dst[idx] = src[idx] & 1;
        }
    }

    for (int i = 1; i < rows; ++i) {
        for (int j = i; j < cols && i * j < cols; ++j) {
            int idx = i * cols + i * j;
            dst[idx] = 1;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 1; c < cols; ++c) {
            int idx = base + c;
            dst[idx] ^= 1;
            dst[idx] += dst[idx - 1];
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int base = r * cols;
        for (int c = 1; c < cols - 1; ++c) {
            int idx = base + c;
            int neighbor_sum =
                src[idx - cols] + src[idx + cols] +
                src[idx - 1] + src[idx + 1];
            dst[idx] += neighbor_sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_neighbor_prefix_map(int rows, int cols, const int *src, int *dst)
{
    if (rows <= 0 || cols <= 0 || src == 0 || dst == 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v_src = __riscv_vle32_v_i32m1((const int32_t *)(src + base + c), vl);
            vint32m1_t v_dst = __riscv_vand_vx_i32m1(v_src, 1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + base + c), v_dst, vl);
            c += (int)vl;
        }
    }

    for (int i = 1; i < rows; ++i) {
        for (int j = i; j < cols && i * j < cols; ++j) {
            int idx = i * cols + i * j;
            dst[idx] = 1;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 1; c < cols; ++c) {
            int idx = base + c;
            dst[idx] ^= 1;
            dst[idx] += dst[idx - 1];
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int base = r * cols;
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)(src + base - cols + c), vl);
            vint32m1_t v_down = __riscv_vle32_v_i32m1((const int32_t *)(src + base + cols + c), vl);
            vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)(src + base + c - 1), vl);
            vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)(src + base + c + 1), vl);

            vint32m1_t v_sum_ud = __riscv_vadd_vv_i32m1(v_up, v_down, vl);
            vint32m1_t v_sum_lr = __riscv_vadd_vv_i32m1(v_left, v_right, vl);
            vint32m1_t v_neighbor_sum = __riscv_vadd_vv_i32m1(v_sum_ud, v_sum_lr, vl);

            vint32m1_t v_dst = __riscv_vle32_v_i32m1((const int32_t *)(dst + base + c), vl);
            vint32m1_t v_out = __riscv_vadd_vv_i32m1(v_dst, v_neighbor_sum, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + base + c), v_out, vl);

            c += (int)vl;
        }
    }
}
