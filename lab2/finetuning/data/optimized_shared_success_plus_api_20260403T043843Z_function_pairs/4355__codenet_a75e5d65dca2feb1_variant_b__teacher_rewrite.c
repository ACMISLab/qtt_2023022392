/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4355
 * Dataset record id: teacher::codenet_a75e5d65dca2feb1_variant_b::grounded_direct_v1
 * sample_id: codenet_a75e5d65dca2feb1_variant_b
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
int blocked_mod_matmul(const int *a, const int *b, int *c,
                       int rows, int cols, int inner,
                       int lda, int ldb, int ldc, int mod) {
    if (!a || !b || !c) return -1;
    if (rows <= 0 || cols <= 0 || inner <= 0 || mod <= 0) return -1;
    if (lda < inner || ldb < cols || ldc < cols) return -1;

    const int block = 16;

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            c[i * ldc + j] = 0;
        }
    }

    for (int ii = 0; ii < rows; ii += block) {
        int i_end = ii + block;
        if (i_end > rows) i_end = rows;

        for (int kk = 0; kk < inner; kk += block) {
            int k_end = kk + block;
            if (k_end > inner) k_end = inner;

            for (int jj = 0; jj < cols; jj += block) {
                int j_end = jj + block;
                if (j_end > cols) j_end = cols;

                for (int i = ii; i < i_end; ++i) {
                    int a_base = i * lda;
                    int c_base = i * ldc;

                    for (int j = jj; j < j_end; ++j) {
                        long long acc = c[c_base + j];

                        for (int k = kk; k < k_end; ++k) {
                            int av = a[a_base + k] % mod;
                            int bv = b[k * ldb + j] % mod;
                            if (av < 0) av += mod;
                            if (bv < 0) bv += mod;
                            acc = (acc + (long long)av * (long long)bv) % mod;
                        }

                        c[c_base + j] = (int)acc;
                    }
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_mod_matmul(const int *a, const int *b, int *c, int rows, int cols, int inner, int lda, int ldb, int ldc, int mod)
{
    if (!a || !b || !c) return -1;
    if (rows <= 0 || cols <= 0 || inner <= 0 || mod <= 0) return -1;
    if (lda < inner || ldb < cols || ldc < cols) return -1;

    const int block = 16;

    for (int i = 0; i < rows; ++i) {
        int base = i * ldc;
        for (int j = 0; j < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(c + base + j, vz, vl);
            j += (int)vl;
        }
    }

    const long long modll = (long long)mod;

    for (int ii = 0; ii < rows; ii += block) {
        int i_end = ii + block;
        if (i_end > rows) i_end = rows;

        for (int kk = 0; kk < inner; kk += block) {
            int k_end = kk + block;
            if (k_end > inner) k_end = inner;

            for (int jj = 0; jj < cols; jj += block) {
                int j_end = jj + block;
                if (j_end > cols) j_end = cols;

                for (int i = ii; i < i_end; ++i) {
                    int a_base = i * lda;
                    int c_base = i * ldc;

                    for (int j = jj; j < j_end;) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));

                        vint32m1_t vc = __riscv_vle32_v_i32m1(c + c_base + j, vl);
                        vint64m2_t vacc = __riscv_vsext_vf2_i64m2(vc, vl);

                        for (int k = kk; k < k_end; ++k) {
                            int av = a[a_base + k] % mod;
                            if (av < 0) av += mod;

                            vint32m1_t vb = __riscv_vle32_v_i32m1(b + k * ldb + j, vl);
                            vint32m1_t bm = __riscv_vrem_vx_i32m1(vb, mod, vl);
                            vbool32_t bm_neg = __riscv_vmslt_vx_i32m1_b32(bm, 0, vl);
                            bm = __riscv_vmerge_vvm_i32m1(bm, __riscv_vadd_vx_i32m1(bm, mod, vl), bm_neg, vl);

                            vint64m2_t prod = __riscv_vwmul_vx_i64m2(bm, av, vl);
                            vacc = __riscv_vadd_vv_i64m2(vacc, prod, vl);
                            vacc = __riscv_vrem_vx_i64m2(vacc, modll, vl);
                        }

                        vint32m1_t outv = __riscv_vnsra_wx_i32m1(vacc, 0, vl);
                        __riscv_vse32_v_i32m1(c + c_base + j, outv, vl);
                        j += (int)vl;
                    }
                }
            }
        }
    }

    return 0;
}
