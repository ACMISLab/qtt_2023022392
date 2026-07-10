/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5481
 * Dataset record id: teacher::codenet_d9eac8341757b22a_variant_a::grounded_direct_v1
 * sample_id: codenet_d9eac8341757b22a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int build_strided_symmetric_matrix(const int *src, int n, int src_stride, int lim, int *mat, int ld)
{
    int i, j;
    int checksum = 0;

    if (!src || !mat || n <= 0 || src_stride <= 0 || ld < n || lim < 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        int si = src[i * src_stride];
        int diag = si + ((i & 3) - 1);

        if (diag > lim) {
            diag = lim;
        } else if (diag < -lim) {
            diag = -lim;
        }

        mat[i * ld + i] = diag;
        checksum += diag;

        for (j = i + 1; j < n; ++j) {
            int sj = src[j * src_stride];
            int v = (si - sj) + (j - i);

            if (v > lim) {
                v = lim;
            } else if (v < -lim) {
                v = -lim;
            }

            if ((i + j) & 1) {
                if (v < lim) {
                    v += 1;
                }
            } else {
                if (v > -lim) {
                    v -= 1;
                }
            }

            mat[i * ld + j] = v;
            mat[j * ld + i] = v;
            checksum += v;
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_symmetric_matrix(const int *src, int n, int src_stride, int lim, int *mat, int ld)
{
    int checksum = 0;

    if (!src || !mat || n <= 0 || src_stride <= 0 || ld < n || lim < 0) {
        return 0;
    }

    const int neg_lim = -lim;
    const long src_byte_stride = (long)src_stride * (long)sizeof(int);
    const long mat_byte_stride = (long)ld * (long)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    int idx_buf[(int)vlmax];
    for (size_t t = 0; t < vlmax; ++t) {
        idx_buf[t] = (int)t;
    }
    const vint32m1_t v_iota = __riscv_vle32_v_i32m1(idx_buf, vlmax);
    const vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ++i) {
        const int si = src[i * src_stride];
        int diag = si + ((i & 3) - 1);

        if (diag > lim) {
            diag = lim;
        } else if (diag < neg_lim) {
            diag = neg_lim;
        }

        mat[i * ld + i] = diag;
        checksum += diag;

        vint32m1_t v_sum_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int j = i + 1; j < n; j += (int)vlmax) {
            const int remaining = n - j;
            const vbool32_t m = __riscv_vmslt_vx_i32m1_b32(v_iota, remaining, vlmax);

            const int *srcp = src + (long)j * (long)src_stride;
            const vint32m1_t vsj = __riscv_vlse32_v_i32m1_m(m, srcp, src_byte_stride, vlmax);

            const vint32m1_t vcol = __riscv_vadd_vx_i32m1(v_iota, j, vlmax);
            const vint32m1_t vji = __riscv_vsub_vx_i32m1(vcol, i, vlmax);
            const vint32m1_t vsi = __riscv_vmv_v_x_i32m1(si, vlmax);

            vint32m1_t v = __riscv_vsub_vv_i32m1(vsi, vsj, vlmax);
            v = __riscv_vadd_vv_i32m1(v, vji, vlmax);

            v = __riscv_vmin_vx_i32m1(v, lim, vlmax);
            v = __riscv_vmax_vx_i32m1(v, neg_lim, vlmax);

            const vint32m1_t vcol_and1 = __riscv_vand_vx_i32m1(vcol, 1, vlmax);
            const vint32m1_t vparity = __riscv_vxor_vx_i32m1(vcol_and1, (i & 1), vlmax);
            const vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(vparity, 0, vlmax);
            const vbool32_t even = __riscv_vmseq_vx_i32m1_b32(vparity, 0, vlmax);

            v = __riscv_vadd_vx_i32m1_m(odd, v, 1, vlmax);
            v = __riscv_vmin_vx_i32m1(v, lim, vlmax);

            v = __riscv_vsub_vx_i32m1_m(even, v, 1, vlmax);
            v = __riscv_vmax_vx_i32m1(v, neg_lim, vlmax);

            __riscv_vse32_v_i32m1_m(m, mat + (long)i * (long)ld + j, v, vlmax);
            __riscv_vsse32_v_i32m1_m(
                m, mat + (long)j * (long)ld + i, mat_byte_stride, v, vlmax);

            v_sum_acc = __riscv_vadd_vv_i32m1_m(m, v_sum_acc, v, vlmax);
        }

        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(v_sum_acc, v_zero, vlmax);
        checksum += __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return checksum;
}
