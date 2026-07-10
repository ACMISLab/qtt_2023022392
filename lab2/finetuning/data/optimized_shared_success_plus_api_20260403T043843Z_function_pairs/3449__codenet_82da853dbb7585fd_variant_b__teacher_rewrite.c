/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3449
 * Dataset record id: teacher::codenet_82da853dbb7585fd_variant_b::grounded_direct_v1
 * sample_id: codenet_82da853dbb7585fd_variant_b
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
void neighborhood_gcd_2x2(const int *matrix, int rows, int cols, int stride, long long *out, int out_stride)
{
    int i = 0;
    while (i + 1 < rows) {
        const int *row0 = matrix + i * stride;
        const int *row1 = row0 + stride;
        long long *dst_row = out + i * out_stride;
        int j = 0;

        while (j + 1 < cols) {
            long long s_all = (long long)row0[j] + row0[j + 1] + row1[j] + row1[j + 1];
            long long s_diag = (long long)row0[j] + row1[j + 1];

            if (s_all < 0) {
                s_all = -s_all;
            }
            if (s_diag < 0) {
                s_diag = -s_diag;
            }

            if (s_all == 0) {
                dst_row[j] = s_diag;
            } else if (s_diag == 0) {
                dst_row[j] = s_all;
            } else {
                long long a = s_all;
                long long b = s_diag;
                long long r;

                while ((r = a % b) != 0) {
                    a = b;
                    b = r;
                }
                dst_row[j] = b;
            }

            j++;
        }

        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_gcd_2x2(const int *matrix, int rows, int cols, int stride, long long *out, int out_stride)
{
    int i = 0;
    while (i + 1 < rows) {
        const int *row0 = matrix + i * stride;
        const int *row1 = row0 + stride;
        long long *dst_row = out + i * out_stride;
        int j = 0;
        const int limit = cols - 1;

        while (j < limit) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - j));

            vint32mf2_t r00_32 = __riscv_vle32_v_i32mf2((const int32_t *)(row0 + j), vl);
            vint32mf2_t r01_32 = __riscv_vle32_v_i32mf2((const int32_t *)(row0 + j + 1), vl);
            vint32mf2_t r10_32 = __riscv_vle32_v_i32mf2((const int32_t *)(row1 + j), vl);
            vint32mf2_t r11_32 = __riscv_vle32_v_i32mf2((const int32_t *)(row1 + j + 1), vl);

            vint64m1_t r00 = __riscv_vsext_vf2_i64m1(r00_32, vl);
            vint64m1_t r01 = __riscv_vsext_vf2_i64m1(r01_32, vl);
            vint64m1_t r10 = __riscv_vsext_vf2_i64m1(r10_32, vl);
            vint64m1_t r11 = __riscv_vsext_vf2_i64m1(r11_32, vl);

            vint64m1_t s_all = __riscv_vadd_vv_i64m1(r00, r01, vl);
            s_all = __riscv_vadd_vv_i64m1(s_all, r10, vl);
            s_all = __riscv_vadd_vv_i64m1(s_all, r11, vl);

            vint64m1_t s_diag = __riscv_vadd_vv_i64m1(r00, r11, vl);

            vint64m1_t sign_all = __riscv_vsra_vx_i64m1(s_all, 63, vl);
            vint64m1_t ax_all = __riscv_vxor_vv_i64m1(s_all, sign_all, vl);
            vint64m1_t abs_all_bits = __riscv_vsub_vv_i64m1(ax_all, sign_all, vl);
            vuint64m1_t a = __riscv_vreinterpret_v_i64m1_u64m1(abs_all_bits);

            vint64m1_t sign_diag = __riscv_vsra_vx_i64m1(s_diag, 63, vl);
            vint64m1_t ax_diag = __riscv_vxor_vv_i64m1(s_diag, sign_diag, vl);
            vint64m1_t abs_diag_bits = __riscv_vsub_vv_i64m1(ax_diag, sign_diag, vl);
            vuint64m1_t b = __riscv_vreinterpret_v_i64m1_u64m1(abs_diag_bits);

            while (1) {
                vbool64_t active = __riscv_vmsne_vx_u64m1_b64(b, 0ULL, vl);
                if (__riscv_vfirst_m_b64(active, vl) < 0) {
                    break;
                }
                vuint64m1_t r = __riscv_vremu_vv_u64m1_m(active, a, b, vl);
                a = __riscv_vmerge_vvm_u64m1(a, b, active, vl);
                b = __riscv_vmerge_vvm_u64m1(b, r, active, vl);
            }

            __riscv_vse64_v_u64m1((uint64_t *)(dst_row + j), a, vl);
            j += (int)vl;
        }

        i++;
    }
}
