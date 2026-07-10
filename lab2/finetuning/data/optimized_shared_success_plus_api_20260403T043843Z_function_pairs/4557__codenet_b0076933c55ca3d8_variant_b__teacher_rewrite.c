/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4557
 * Dataset record id: teacher::codenet_b0076933c55ca3d8_variant_b::grounded_direct_v1
 * sample_id: codenet_b0076933c55ca3d8_variant_b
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
int count_prime_neighborhoods(const int *matrix, int rows, int cols, int matrix_stride,
                              unsigned char *prime_mask, int mask_stride) {
    int prime_count = 0;

    for (int r = 0; r < rows; ++r) {
        unsigned char *mask_row = prime_mask + r * mask_stride;
        for (int c = 0; c < cols; ++c) {
            mask_row[c] = 0;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_up = matrix + (r - 1) * matrix_stride;
        const int *row_mid = matrix + r * matrix_stride;
        const int *row_down = matrix + (r + 1) * matrix_stride;
        unsigned char *mask_row = prime_mask + r * mask_stride;

        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            sum += row_up[c - 1] + row_up[c] + row_up[c + 1];
            sum += row_mid[c - 1] + row_mid[c] + row_mid[c + 1];
            sum += row_down[c - 1] + row_down[c] + row_down[c + 1];

            if (sum < 0) {
                sum = -sum;
            }

            int is_prime = (sum >= 2);
            for (int d = 2; (long long)d * (long long)d <= (long long)sum; ++d) {
                if (sum % d == 0) {
                    is_prime = 0;
                    break;
                }
            }

            mask_row[c] = (unsigned char)is_prime;
            prime_count += is_prime;
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_prime_neighborhoods(const int *matrix, int rows, int cols, int matrix_stride, unsigned char *prime_mask, int mask_stride)
{
    for (int r = 0; r < rows; ++r) {
        unsigned char *mask_row = prime_mask + r * mask_stride;
        for (int c = 0; c < cols; ++c) {
            mask_row[c] = 0;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *row_up = matrix + (r - 1) * matrix_stride;
        const int *row_mid = matrix + r * matrix_stride;
        const int *row_down = matrix + (r + 1) * matrix_stride;
        unsigned char *mask_row = prime_mask + r * mask_stride;

        int c = 1;
        while (c < cols - 1) {
            int remaining = (cols - 1) - c;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t up_l = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c - 1), vl);
            vint32m1_t up_m = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
            vint32m1_t up_r = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c + 1), vl);

            vint32m1_t mid_l = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c - 1), vl);
            vint32m1_t mid_m = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c), vl);
            vint32m1_t mid_r = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c + 1), vl);

            vint32m1_t down_l = __riscv_vle32_v_i32m1((const int32_t *)(row_down + c - 1), vl);
            vint32m1_t down_m = __riscv_vle32_v_i32m1((const int32_t *)(row_down + c), vl);
            vint32m1_t down_r = __riscv_vle32_v_i32m1((const int32_t *)(row_down + c + 1), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, up_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, down_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, down_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, down_r, vl);

            const vint32m1_t sign32 = __riscv_vsra_vx_i32m1(sum, 31, vl);
            const vint32m1_t abs32 = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(sum, sign32, vl), sign32, vl);

            const vint64m2_t sum64 = __riscv_vwadd_vx_i64m2(sum, 0, vl);
            const vint64m2_t sign64 = __riscv_vsra_vx_i64m2(sum64, 63, vl);
            const vint64m2_t abs64 = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(sum64, sign64, vl), sign64, vl);

            const vbool32_t ge2 = __riscv_vmsgt_vx_i32m1_b32(abs32, 1, vl);
            const vbool32_t eq2 = __riscv_vmseq_vx_i32m1_b32(abs32, 2, vl);
            const vint32m1_t lsb = __riscv_vand_vx_i32m1(abs32, 1, vl);
            const vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(lsb, 0, vl);
            const vbool32_t ge2_odd = __riscv_vmand_mm_b32(ge2, odd, vl);

            const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vone32 = __riscv_vmv_v_x_i32m1(1, vl);

            vint32m1_t prime_flag = __riscv_vmv_v_x_i32m1(0, vl);
            prime_flag = __riscv_vmerge_vvm_i32m1(prime_flag, vone32, eq2, vl);
            prime_flag = __riscv_vmerge_vvm_i32m1(prime_flag, vone32, ge2_odd, vl);

            for (int32_t d = 3;; d += 2) {
                const long long d2m1 = (long long)d * (long long)d - 1;
                const vbool32_t active =
                    __riscv_vmand_mm_b32(__riscv_vmsne_vx_i32m1_b32(prime_flag, 0, vl),
                                         __riscv_vmsgt_vx_i64m2_b32(abs64, d2m1, vl), vl);
                if (__riscv_vcpop_m_b32(active, vl) == 0) {
                    break;
                }

                const vint32m1_t q = __riscv_vdiv_vx_i32m1(abs32, d, vl);
                const vint32m1_t prod = __riscv_vmul_vx_i32m1(q, d, vl);
                const vint32m1_t rem = __riscv_vsub_vv_i32m1(abs32, prod, vl);
                const vbool32_t div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
                const vbool32_t composite = __riscv_vmand_mm_b32(active, div0, vl);
                prime_flag = __riscv_vmerge_vvm_i32m1(prime_flag, vzero32, composite, vl);
            }

            const vbool32_t is_prime = __riscv_vmsne_vx_i32m1_b32(prime_flag, 0, vl);
            const vuint8mf4_t out =
                __riscv_vmerge_vvm_u8mf4(__riscv_vmv_v_x_u8mf4(0, vl), __riscv_vmv_v_x_u8mf4(1, vl), is_prime, vl);
            __riscv_vse8_v_u8mf4((uint8_t *)(mask_row + c), out, vl);

            vcnt = __riscv_vadd_vv_i32m1(vcnt, prime_flag, vl);
            c += (int)vl;
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax));
}
