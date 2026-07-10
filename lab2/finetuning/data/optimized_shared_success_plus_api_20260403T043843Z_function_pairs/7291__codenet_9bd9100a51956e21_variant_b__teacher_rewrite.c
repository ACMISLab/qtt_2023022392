/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7291
 * Dataset record id: teacher::codenet_9bd9100a51956e21_variant_b::grounded_direct_v1
 * sample_id: codenet_9bd9100a51956e21_variant_b
 * split: test
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
long long matrix_neighbor_digit_total(const int *mat, int rows, int cols, int stride) {
    if (mat == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    long long total = 0;
    int r = 1;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            long long neighborhood_sum =
                (long long)mat[(r - 1) * stride + (c - 1)] +
                (long long)mat[(r - 1) * stride + c] +
                (long long)mat[(r - 1) * stride + (c + 1)] +
                (long long)mat[r * stride + (c - 1)] +
                (long long)mat[r * stride + c] +
                (long long)mat[r * stride + (c + 1)] +
                (long long)mat[(r + 1) * stride + (c - 1)] +
                (long long)mat[(r + 1) * stride + c] +
                (long long)mat[(r + 1) * stride + (c + 1)];

            if (neighborhood_sum < 0) {
                neighborhood_sum = -neighborhood_sum;
            }

            long long digit_sum = 0;
            while (neighborhood_sum > 0) {
                digit_sum += neighborhood_sum % 10;
                neighborhood_sum /= 10;
            }

            total += digit_sum;
            c++;
        }
        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long matrix_neighbor_digit_total(const int *mat, int rows, int cols, int stride) {
    if (mat == 0 || rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vuint64m2_t total_acc = __riscv_vmv_v_x_u64m2(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *rowm1 = mat + (size_t)(r - 1) * (size_t)stride;
        const int *row0 = mat + (size_t)r * (size_t)stride;
        const int *rowp1 = mat + (size_t)(r + 1) * (size_t)stride;

        int c = 1;
        while (c < cols - 1) {
            size_t remaining = (size_t)((cols - 1) - c);
            size_t vl = __riscv_vsetvl_e64m2(remaining);

            vint64m2_t sum64 = __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(rowm1 + (c - 1), vl), vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64,
                                         __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(rowm1 + c, vl), vl),
                                         vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64,
                                         __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(rowm1 + (c + 1), vl), vl),
                                         vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64,
                                         __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(row0 + (c - 1), vl), vl),
                                         vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64,
                                         __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(row0 + c, vl), vl),
                                         vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64,
                                         __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(row0 + (c + 1), vl), vl),
                                         vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64,
                                         __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(rowp1 + (c - 1), vl), vl),
                                         vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64,
                                         __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(rowp1 + c, vl), vl),
                                         vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64,
                                         __riscv_vsext_vf2_i64m2(__riscv_vle32_v_i32m1(rowp1 + (c + 1), vl), vl),
                                         vl);

            vint64m2_t sign = __riscv_vsra_vx_i64m2(sum64, 63, vl);
            sum64 = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(sum64, sign, vl), sign, vl);
            vuint64m2_t val = __riscv_vreinterpret_v_i64m2_u64m2(sum64);

            vuint64m2_t digit_sum = __riscv_vmv_v_x_u64m2(0, vl);
            vbool32_t active = __riscv_vmsne_vx_u64m2_b32(val, 0, vl);

            while (__riscv_vcpop_m_b32(active, vl) != 0) {
                vuint64m2_t rem = __riscv_vremu_vx_u64m2_m(active, val, 10, vl);
                digit_sum = __riscv_vadd_vv_u64m2_m(active, digit_sum, rem, vl);
                val = __riscv_vdivu_vx_u64m2_m(active, val, 10, vl);
                active = __riscv_vmsne_vx_u64m2_b32(val, 0, vl);
            }

            total_acc = __riscv_vadd_vv_u64m2(total_acc, digit_sum, vl);
            c += (int)vl;
        }
    }

    vuint64m1_t total_red = __riscv_vredsum_vs_u64m2_u64m1(total_acc, __riscv_vmv_v_x_u64m1(0, 1), vlmax);
    unsigned long long total = (unsigned long long)__riscv_vmv_x_s_u64m1_u64(total_red);
    return (long long)total;
}
