/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0993
 * Dataset record id: teacher::codenet_22b2a143f9e1e528_variant_b::grounded_direct_v1
 * sample_id: codenet_22b2a143f9e1e528_variant_b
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
int neighborhood_factor_transform(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int out_idx = r * stride + c;

            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[out_idx] = 0;
            } else {
                int sum = 0;
                int dr = -1;
                while (dr <= 1) {
                    int dc = -1;
                    while (dc <= 1) {
                        int v = src[(r + dr) * stride + (c + dc)];
                        if (v < 0) {
                            v = -v;
                        }
                        sum += v;
                        dc++;
                    }
                    dr++;
                }

                int n = sum;
                int score = 0;

                while (n > 0 && (n % 2) == 0) {
                    n /= 2;
                    score += 2;
                }

                int j = 3;
                while (n > 1 && j <= n / j) {
                    int count = 0;
                    while (n % j == 0) {
                        n /= j;
                        count++;
                    }
                    if (count > 0) {
                        score += count * j;
                    }
                    j += 2;
                }

                if (n > 1) {
                    score += n;
                }

                dst[out_idx] = score;
            }

            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_factor_transform(const int *src, int *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; r++) {
        int base = r * stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst + base + c, vz, vl);
            c += (int)vl;
        }
    }

    if (rows > 2 && cols > 2) {
        for (int r = 1; r < rows - 1; r++) {
            const int *row0 = src + (r - 1) * stride;
            const int *row1 = src + r * stride;
            const int *row2 = src + (r + 1) * stride;
            int *drow = dst + r * stride;

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c - 1), vl);
                vint32m1_t s00 = __riscv_vsra_vx_i32m1(v00, 31, vl);
                v00 = __riscv_vxor_vv_i32m1(v00, s00, vl);
                v00 = __riscv_vsub_vv_i32m1(v00, s00, vl);

                vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
                vint32m1_t s01 = __riscv_vsra_vx_i32m1(v01, 31, vl);
                v01 = __riscv_vxor_vv_i32m1(v01, s01, vl);
                v01 = __riscv_vsub_vv_i32m1(v01, s01, vl);

                vint32m1_t v02 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
                vint32m1_t s02 = __riscv_vsra_vx_i32m1(v02, 31, vl);
                v02 = __riscv_vxor_vv_i32m1(v02, s02, vl);
                v02 = __riscv_vsub_vv_i32m1(v02, s02, vl);

                vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c - 1), vl);
                vint32m1_t s10 = __riscv_vsra_vx_i32m1(v10, 31, vl);
                v10 = __riscv_vxor_vv_i32m1(v10, s10, vl);
                v10 = __riscv_vsub_vv_i32m1(v10, s10, vl);

                vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
                vint32m1_t s11 = __riscv_vsra_vx_i32m1(v11, 31, vl);
                v11 = __riscv_vxor_vv_i32m1(v11, s11, vl);
                v11 = __riscv_vsub_vv_i32m1(v11, s11, vl);

                vint32m1_t v12 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);
                vint32m1_t s12 = __riscv_vsra_vx_i32m1(v12, 31, vl);
                v12 = __riscv_vxor_vv_i32m1(v12, s12, vl);
                v12 = __riscv_vsub_vv_i32m1(v12, s12, vl);

                vint32m1_t v20 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c - 1), vl);
                vint32m1_t s20 = __riscv_vsra_vx_i32m1(v20, 31, vl);
                v20 = __riscv_vxor_vv_i32m1(v20, s20, vl);
                v20 = __riscv_vsub_vv_i32m1(v20, s20, vl);

                vint32m1_t v21 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c), vl);
                vint32m1_t s21 = __riscv_vsra_vx_i32m1(v21, 31, vl);
                v21 = __riscv_vxor_vv_i32m1(v21, s21, vl);
                v21 = __riscv_vsub_vv_i32m1(v21, s21, vl);

                vint32m1_t v22 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c + 1), vl);
                vint32m1_t s22 = __riscv_vsra_vx_i32m1(v22, 31, vl);
                v22 = __riscv_vxor_vv_i32m1(v22, s22, vl);
                v22 = __riscv_vsub_vv_i32m1(v22, s22, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

                vint32m1_t vn = vsum;
                vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vl);

                for (;;) {
                    vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vn, 0, vl);
                    vint32m1_t vand1 = __riscv_vand_vx_i32m1(vn, 1, vl);
                    vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
                    vbool32_t m = __riscv_vmand_mm_b32(mpos, meven, vl);
                    if (__riscv_vfirst_m_b32(m, vl) < 0) {
                        break;
                    }
                    vscore = __riscv_vadd_vx_i32m1_m(m, vscore, 2, vl);
                    vn = __riscv_vsra_vx_i32m1_m(m, vn, 1, vl);
                }

                for (int j = 3;; j += 2) {
                    int64_t j2_64 = (int64_t)j * (int64_t)j;
                    if (j2_64 > (int64_t)INT32_MAX) {
                        break;
                    }
                    int32_t j2 = (int32_t)j2_64;

                    vbool32_t mgt1 = __riscv_vmsgt_vx_i32m1_b32(vn, 1, vl);
                    vbool32_t mgej2 = __riscv_vmsgt_vx_i32m1_b32(vn, j2 - 1, vl);
                    vbool32_t mtrial = __riscv_vmand_mm_b32(mgt1, mgej2, vl);
                    if (__riscv_vfirst_m_b32(mtrial, vl) < 0) {
                        break;
                    }

                    for (;;) {
                        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vn, j, vl);
                        vbool32_t mrem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                        vbool32_t mdiv = __riscv_vmand_mm_b32(mtrial, mrem0, vl);
                        if (__riscv_vfirst_m_b32(mdiv, vl) < 0) {
                            break;
                        }
                        vn = __riscv_vdiv_vx_i32m1_m(mdiv, vn, j, vl);
                        vscore = __riscv_vadd_vx_i32m1_m(mdiv, vscore, j, vl);
                    }
                }

                vbool32_t mprime = __riscv_vmsgt_vx_i32m1_b32(vn, 1, vl);
                vscore = __riscv_vadd_vv_i32m1_m(mprime, vscore, vn, vl);
                __riscv_vse32_v_i32m1((int32_t *)(drow + c), vscore, vl);

                c += (int)vl;
            }
        }
    }

    return 0;
}
