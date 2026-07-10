/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3402
 * Dataset record id: teacher::codenet_8138fd2f13e15907_variant_b::grounded_direct_v1
 * sample_id: codenet_8138fd2f13e15907_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int build_increasing_chain_matrix(const int *values, int n, int depth, int *matrix) {
    if (values == 0 || matrix == 0 || n <= 0 || depth <= 0) {
        return 0;
    }
    if (depth > n) {
        depth = n;
    }

    for (int d = 0; d <= depth; ++d) {
        int *row = matrix + d * n;
        for (int j = 0; j < n; ++j) {
            row[j] = 0;
        }
    }

    int *base = matrix + n;
    for (int j = 0; j < n; ++j) {
        base[j] = values[j];
    }

    for (int d = 2; d <= depth; ++d) {
        int *prev = matrix + (d - 1) * n;
        int *curr = matrix + d * n;
        int start_j = d - 1;

        for (int block = start_j; block < n; block += 8) {
            int block_end = block + 8;
            if (block_end > n) {
                block_end = n;
            }

            for (int j = block; j < block_end; ++j) {
                long long total = 0;
                for (int i = d - 2; i < j; ++i) {
                    int diff = values[j] - values[i];
                    if (diff < 0) {
                        diff = -diff;
                    }
                    total += (long long)prev[i] + (long long)diff;
                }
                curr[j] = (int)(total % 2147483647LL);
            }
        }
    }

    long long checksum = 0;
    for (int d = 1; d <= depth; ++d) {
        int *row = matrix + d * n;
        for (int j = d - 1; j < n; ++j) {
            checksum += row[j];
        }
    }

    return (int)(checksum % 2147483647LL);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_increasing_chain_matrix(const int *values, int n, int depth, int *matrix)
{
    const long long mod = 2147483647LL;
    if (values == 0 || matrix == 0 || n <= 0 || depth <= 0) {
        return 0;
    }
    if (depth > n) {
        depth = n;
    }

    for (int d = 0; d <= depth; ++d) {
        int *row = matrix + d * n;
        for (int j = 0; j < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row + j, vz, vl);
            j += (int)vl;
        }
    }

    int *base = matrix + n;
    for (int j = 0; j < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        vint32m1_t vv = __riscv_vle32_v_i32m1(values + j, vl);
        __riscv_vse32_v_i32m1(base + j, vv, vl);
        j += (int)vl;
    }

    for (int d = 2; d <= depth; ++d) {
        int *prev = matrix + (d - 1) * n;
        int *curr = matrix + d * n;
        int start_j = d - 1;

        for (int block = start_j; block < n; block += 8) {
            int block_end = block + 8;
            if (block_end > n) {
                block_end = n;
            }

            for (int j = block; j < block_end; ++j) {
                const int vj = values[j];
                const int i0 = d - 2;
                const int len = j - i0;

                size_t vlmax = __riscv_vsetvl_e64m2((size_t)len);
                vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

                int i = i0;
                while (i < j) {
                    size_t vl = __riscv_vsetvl_e64m2((size_t)(j - i));
                    vint32m1_t vp = __riscv_vle32_v_i32m1(prev + i, vl);
                    vint32m1_t vi = __riscv_vle32_v_i32m1(values + i, vl);

                    vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vi, vj, vl);
                    vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                    vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
                    vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);
                    vint64m2_t vterm = __riscv_vwadd_vv_i64m2(vp, vabs, vl);
                    vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, vterm, vl);

                    i += (int)vl;
                }

                vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, (size_t)1);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
                long long total = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
                curr[j] = (int)(total % mod);
            }
        }
    }

    long long checksum = 0;
    for (int d = 1; d <= depth; ++d) {
        int *row = matrix + d * n;
        int j = d - 1;
        if (j < n) {
            size_t vlmax = __riscv_vsetvl_e64m2((size_t)(n - j));
            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

            while (j < n) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(n - j));
                vint32m1_t vr32 = __riscv_vle32_v_i32m1(row + j, vl);
                vint64m2_t vr64 = __riscv_vwadd_vx_i64m2(vr32, 0, vl);
                vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, vr64, vl);
                j += (int)vl;
            }

            vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, (size_t)1);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
            checksum += (long long)__riscv_vmv_x_s_i64m1_i64(vred);
        }
    }

    return (int)(checksum % mod);
}
