/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0481
 * Dataset record id: teacher::codenet_0dc9df9b0216e556_variant_b::grounded_direct_v1
 * sample_id: codenet_0dc9df9b0216e556_variant_b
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
long long block_stencil_score(const int *matrix, int rows, int cols, int d) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || d <= 0) {
        return 0;
    }

    int min_dim = rows < cols ? rows : cols;
    long long total = 0;
    int layer = 1;

    while (d * layer <= min_dim - d) {
        int offset = d * layer;
        long long weight = (long long)offset * (long long)offset;

        int r = offset;
        while (r < rows - offset) {
            int c = offset;
            while (c < cols - offset) {
                long long neighborhood = 0;

                int rr = r - d;
                while (rr <= r + d) {
                    int cc = c - d;
                    while (cc <= c + d) {
                        neighborhood += matrix[rr * cols + cc];
                        cc += d;
                    }
                    rr += d;
                }

                total += neighborhood * weight;
                c += d;
            }
            r += d;
        }

        layer++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long block_stencil_score(const int *matrix, int rows, int cols, int d)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || d <= 0) {
        return 0;
    }

    int min_dim = rows < cols ? rows : cols;
    ptrdiff_t stride_bytes = (ptrdiff_t)d * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vtotal = __riscv_vmv_v_x_i64m2(0, vlmax);
    int layer = 1;

    while (d * layer <= min_dim - d) {
        int offset = d * layer;
        long long weight = (long long)offset * (long long)offset;

        int r = offset;
        while (r < rows - offset) {
            const int *row_up = matrix + (r - d) * cols;
            const int *row_mid = matrix + r * cols;
            const int *row_dn = matrix + (r + d) * cols;
            int c = offset;
            while (c < cols - offset) {
                int remaining = (cols - offset - c + d - 1) / d;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t v00 = __riscv_vlse32_v_i32m1(row_up + (c - d), stride_bytes, vl);
                vint32m1_t v01 = __riscv_vlse32_v_i32m1(row_up + c, stride_bytes, vl);
                vint32m1_t v02 = __riscv_vlse32_v_i32m1(row_up + (c + d), stride_bytes, vl);

                vint32m1_t v10 = __riscv_vlse32_v_i32m1(row_mid + (c - d), stride_bytes, vl);
                vint32m1_t v11 = __riscv_vlse32_v_i32m1(row_mid + c, stride_bytes, vl);
                vint32m1_t v12 = __riscv_vlse32_v_i32m1(row_mid + (c + d), stride_bytes, vl);

                vint32m1_t v20 = __riscv_vlse32_v_i32m1(row_dn + (c - d), stride_bytes, vl);
                vint32m1_t v21 = __riscv_vlse32_v_i32m1(row_dn + c, stride_bytes, vl);
                vint32m1_t v22 = __riscv_vlse32_v_i32m1(row_dn + (c + d), stride_bytes, vl);

                vint64m2_t vsum = __riscv_vsext_vf2_i64m2(v00, vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v01, vl), vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v02, vl), vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v10, vl), vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v11, vl), vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v12, vl), vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v20, vl), vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v21, vl), vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(v22, vl), vl);

                vint64m2_t vweighted = __riscv_vmul_vx_i64m2(vsum, (int64_t)weight, vl);
                vtotal = __riscv_vadd_vv_i64m2(vtotal, vweighted, vl);

                c += (int)vl * d;
            }
            r += d;
        }

        layer++;
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vreduced = __riscv_vredsum_vs_i64m2_i64m1(vtotal, vzero, vlmax);
    int64_t total = 0;
    __riscv_vse64_v_i64m1(&total, vreduced, vl1);
    return (long long)total;
}
