/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1492
 * Dataset record id: teacher::codenet_3580e20b2bda265b_variant_b::grounded_direct_v1
 * sample_id: codenet_3580e20b2bda265b_variant_b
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
int prime_neighborhood_score(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    const int primes[9] = {2, 3, 5, 7, 11, 13, 17, 19, 23};

    if (!src || !dst || rows < 3 || cols < 3 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[r * dst_stride + c] = 0;
        }
    }

    int written = 0;
    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int acc = 0;
            int p = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = src + (r + dr) * src_stride + (c - 1);
                for (int dc = 0; dc < 3; ++dc) {
                    acc += row_ptr[dc] * primes[p];
                    ++p;
                }
            }
            dst[r * dst_stride + c] = acc;
            ++written;
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_neighborhood_score(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (!src || !dst || rows < 3 || cols < 3 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + r * dst_stride + c), vz, vl);
            c += (int)vl;
        }
    }

    int written = 0;
    const int n = cols - 2;

    for (int r = 1; r < rows - 1; ++r) {
        const int *rowm1 = src + (r - 1) * src_stride;
        const int *row0  = src + r * src_stride;
        const int *rowp1 = src + (r + 1) * src_stride;
        int *out_row = dst + r * dst_stride + 1;

        int x = 0;
        while (x < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - x));

            vint32m1_t s00 = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + x + 0), vl);
            vint32m1_t s01 = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + x + 1), vl);
            vint32m1_t s02 = __riscv_vle32_v_i32m1((const int32_t *)(rowm1 + x + 2), vl);

            vint32m1_t s10 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + x + 0), vl);
            vint32m1_t s11 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + x + 1), vl);
            vint32m1_t s12 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + x + 2), vl);

            vint32m1_t s20 = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + x + 0), vl);
            vint32m1_t s21 = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + x + 1), vl);
            vint32m1_t s22 = __riscv_vle32_v_i32m1((const int32_t *)(rowp1 + x + 2), vl);

            vint32m1_t acc = __riscv_vmul_vx_i32m1(s00, 2, vl);
            acc = __riscv_vadd_vv_i32m1(acc, __riscv_vmul_vx_i32m1(s01, 3, vl), vl);
            acc = __riscv_vadd_vv_i32m1(acc, __riscv_vmul_vx_i32m1(s02, 5, vl), vl);

            acc = __riscv_vadd_vv_i32m1(acc, __riscv_vmul_vx_i32m1(s10, 7, vl), vl);
            acc = __riscv_vadd_vv_i32m1(acc, __riscv_vmul_vx_i32m1(s11, 11, vl), vl);
            acc = __riscv_vadd_vv_i32m1(acc, __riscv_vmul_vx_i32m1(s12, 13, vl), vl);

            acc = __riscv_vadd_vv_i32m1(acc, __riscv_vmul_vx_i32m1(s20, 17, vl), vl);
            acc = __riscv_vadd_vv_i32m1(acc, __riscv_vmul_vx_i32m1(s21, 19, vl), vl);
            acc = __riscv_vadd_vv_i32m1(acc, __riscv_vmul_vx_i32m1(s22, 23, vl), vl);

            __riscv_vse32_v_i32m1((int32_t *)(out_row + x), acc, vl);

            x += (int)vl;
            written += (int)vl;
        }
    }

    return written;
}
