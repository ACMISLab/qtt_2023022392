/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3540
 * Dataset record id: teacher::codenet_87d038854e4279e9_variant_b::grounded_direct_v1
 * sample_id: codenet_87d038854e4279e9_variant_b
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
void block_matmul_mod(
    int rows,
    int cols,
    int inner,
    int block,
    int mod,
    const int a[rows][inner],
    const int b[inner][cols],
    int c[rows][cols])
{
    int i, j, k, ii, jj, kk;

    if (block < 1) {
        block = 16;
    }

    for (i = 0; i < rows; ++i) {
        for (j = 0; j < cols; ++j) {
            c[i][j] = 0;
        }
    }

    for (ii = 0; ii < rows; ii += block) {
        int i_end = ii + block;
        if (i_end > rows) {
            i_end = rows;
        }

        for (kk = 0; kk < inner; kk += block) {
            int k_end = kk + block;
            if (k_end > inner) {
                k_end = inner;
            }

            for (jj = 0; jj < cols; jj += block) {
                int j_end = jj + block;
                if (j_end > cols) {
                    j_end = cols;
                }

                for (i = ii; i < i_end; ++i) {
                    for (k = kk; k < k_end; ++k) {
                        long long a_ik = (long long)a[i][k];
                        for (j = jj; j < j_end; ++j) {
                            long long val = (long long)c[i][j] + a_ik * (long long)b[k][j];
                            if (mod > 1) {
                                val %= mod;
                                if (val < 0) {
                                    val += mod;
                                }
                            }
                            c[i][j] = (int)val;
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_matmul_mod(int rows, int cols, int inner, int block, int mod, const int a[rows][inner], const int b[inner][cols], int c[rows][cols])
{
    int i, j, k, ii, jj, kk;

    if (block < 1) {
        block = 16;
    }

    for (i = 0; i < rows; ++i) {
        j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&c[i][j], vz, vl);
            j += (int)vl;
        }
    }

    for (ii = 0; ii < rows; ii += block) {
        int i_end = ii + block;
        if (i_end > rows) {
            i_end = rows;
        }

        for (kk = 0; kk < inner; kk += block) {
            int k_end = kk + block;
            if (k_end > inner) {
                k_end = inner;
            }

            for (jj = 0; jj < cols; jj += block) {
                int j_end = jj + block;
                if (j_end > cols) {
                    j_end = cols;
                }

                for (i = ii; i < i_end; ++i) {
                    for (k = kk; k < k_end; ++k) {
                        int32_t a_ik = (int32_t)a[i][k];
                        j = jj;
                        while (j < j_end) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                            vint32m1_t vc32 = __riscv_vle32_v_i32m1((const int32_t *)&c[i][j], vl);
                            vint32m1_t vb32 = __riscv_vle32_v_i32m1((const int32_t *)&b[k][j], vl);

                            vint64m2_t vc64 = __riscv_vsext_vf2_i64m2(vc32, vl);
                            vint64m2_t vb64 = __riscv_vsext_vf2_i64m2(vb32, vl);
                            vint64m2_t va64 = __riscv_vmv_v_x_i64m2((int64_t)a_ik, vl);

                            vint64m2_t vprod64 = __riscv_vmul_vv_i64m2(vb64, va64, vl);
                            vint64m2_t vsum64 = __riscv_vadd_vv_i64m2(vc64, vprod64, vl);

                            if (mod > 1) {
                                int64_t mod64 = (int64_t)mod;
                                vint64m2_t vmod = __riscv_vrem_vx_i64m2(vsum64, mod64, vl);
                                vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(vmod, 0, vl);
                                vmod = __riscv_vmerge_vvm_i64m2(vmod, __riscv_vadd_vx_i64m2(vmod, mod64, vl), mneg, vl);
                                __riscv_vse32_v_i32m1((int32_t *)&c[i][j], __riscv_vncvt_x_x_w_i32m1(vmod, vl), vl);
                            } else {
                                __riscv_vse32_v_i32m1((int32_t *)&c[i][j], __riscv_vncvt_x_x_w_i32m1(vsum64, vl), vl);
                            }

                            j += (int)vl;
                        }
                    }
                }
            }
        }
    }
}
