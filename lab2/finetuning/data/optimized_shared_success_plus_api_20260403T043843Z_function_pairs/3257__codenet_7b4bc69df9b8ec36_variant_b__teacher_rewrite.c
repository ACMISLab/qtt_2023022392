/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3257
 * Dataset record id: teacher::codenet_7b4bc69df9b8ec36_variant_b::grounded_direct_v1
 * sample_id: codenet_7b4bc69df9b8ec36_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int fuse_grid_digits(const int *grid_a, const int *grid_b, int rows, int cols, int *result)
{
    int carry = 0;
    int r = 0;

    if (grid_a == 0 || grid_b == 0 || result == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            result[r * cols + c] = 0;
            c++;
        }
        r++;
    }

    r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int idx = r * cols + c;
            int total = carry;

            total += grid_a[idx - cols - 1] + grid_a[idx - cols] + grid_a[idx - cols + 1];
            total += grid_a[idx - 1] + grid_a[idx] + grid_a[idx + 1];
            total += grid_a[idx + cols - 1] + grid_a[idx + cols] + grid_a[idx + cols + 1];

            total += grid_b[idx - cols - 1] + grid_b[idx - cols] + grid_b[idx - cols + 1];
            total += grid_b[idx - 1] + grid_b[idx] + grid_b[idx + 1];
            total += grid_b[idx + cols - 1] + grid_b[idx + cols] + grid_b[idx + cols + 1];

            result[idx] = total % 1024;
            carry = total / 1024;
            c++;
        }
        r++;
    }

    return carry;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_grid_digits(const int *grid_a, const int *grid_b, int rows, int cols, int *result)
{
    int carry = 0;
    int r = 0;

    if (grid_a == 0 || grid_b == 0 || result == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    {
        int total_elems = rows * cols;
        int i = 0;
        while (i < total_elems) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total_elems - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(result + i), vz, vl);
            i += (int)vl;
        }
    }

    r = 1;
    while (r < rows - 1) {
        int c = 1;
        int row_base = r * cols;
        while (c < cols - 1) {
            int remaining = (cols - 1) - c;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            int idx = row_base + c;

            vint32m1_t s = __riscv_vle32_v_i32m1((const int32_t *)(grid_a + idx - cols - 1), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_a + idx - cols), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_a + idx - cols + 1), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_a + idx - 1), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_a + idx), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_a + idx + 1), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_a + idx + cols - 1), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_a + idx + cols), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_a + idx + cols + 1), vl), vl);

            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_b + idx - cols - 1), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_b + idx - cols), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_b + idx - cols + 1), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_b + idx - 1), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_b + idx), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_b + idx + 1), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_b + idx + cols - 1), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_b + idx + cols), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(grid_b + idx + cols + 1), vl), vl);

            {
                vint32m1_t tmp = s;
                for (size_t k = 0; k < vl; ++k) {
                    int total = (int)__riscv_vmv_x_s_i32m1_i32(tmp) + carry;
                    result[idx + (int)k] = total % 1024;
                    carry = total / 1024;
                    tmp = __riscv_vslidedown_vx_i32m1(tmp, 1, vl);
                }
            }

            c += (int)vl;
        }
        r++;
    }

    return carry;
}
