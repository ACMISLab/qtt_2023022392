/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6892
 * Dataset record id: teacher::codenet_7ad16483d9951523_variant_a::grounded_direct_v1
 * sample_id: codenet_7ad16483d9951523_variant_a
 * split: val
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
int merge_stride_conditional_reduce(const int *x, int lb1, int ub1, int lb2, int ub2, int stride, int pivot, int *out, long long *score)
{
    int i = lb1;
    int j = lb2;
    int k = 0;
    long long acc = 0;

    if (stride < 1) {
        stride = 1;
    }

    while (i <= ub1 && j <= ub2) {
        int picked;
        if (x[i] <= x[j]) {
            picked = x[i++];
        } else {
            picked = x[j++];
        }

        if ((k % stride) == 0) {
            out[k] = picked;
        } else {
            out[k] = out[k - 1] + picked;
        }

        if (out[k] > pivot) {
            acc += out[k];
        } else {
            acc -= out[k];
        }
        k++;
    }

    while (i <= ub1) {
        int picked = x[i++];

        if ((k % stride) == 0) {
            out[k] = picked;
        } else {
            out[k] = out[k - 1] + picked;
        }

        if (out[k] > pivot) {
            acc += out[k];
        } else {
            acc -= out[k];
        }
        k++;
    }

    while (j <= ub2) {
        int picked = x[j++];

        if ((k % stride) == 0) {
            out[k] = picked;
        } else {
            out[k] = out[k - 1] + picked;
        }

        if (out[k] > pivot) {
            acc += out[k];
        } else {
            acc -= out[k];
        }
        k++;
    }

    if (score != 0) {
        *score = acc;
    }
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int merge_stride_conditional_reduce(const int *x, int lb1, int ub1, int lb2, int ub2, int stride, int pivot, int *out, long long *score)
{
    int i = lb1;
    int j = lb2;
    int k = 0;
    long long acc = 0;

    if (stride < 1) {
        stride = 1;
    }

    while (i <= ub1 && j <= ub2) {
        int picked;
        if (x[i] <= x[j]) {
            picked = x[i++];
        } else {
            picked = x[j++];
        }

        if ((k % stride) == 0) {
            out[k] = picked;
        } else {
            out[k] = out[k - 1] + picked;
        }

        if (out[k] > pivot) {
            acc += out[k];
        } else {
            acc -= out[k];
        }
        k++;
    }

    if (stride == 1) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (i <= ub1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(ub1 - i + 1));
            vint32m1_t vx = __riscv_vle32_v_i32m1(x + i, vl);
            __riscv_vse32_v_i32m1(out + k, vx, vl);

            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vx, pivot, vl);
            vint64m2_t vwide = __riscv_vsext_vf2_i64m2(vx, vl);
            vint64m2_t vneg = __riscv_vneg_v_i64m2(vwide, vl);
            vint64m2_t vsel = __riscv_vmerge_vvm_i64m2(vneg, vwide, m, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vsel, vl);

            i += (int)vl;
            k += (int)vl;
        }

        while (j <= ub2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(ub2 - j + 1));
            vint32m1_t vx = __riscv_vle32_v_i32m1(x + j, vl);
            __riscv_vse32_v_i32m1(out + k, vx, vl);

            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(vx, pivot, vl);
            vint64m2_t vwide = __riscv_vsext_vf2_i64m2(vx, vl);
            vint64m2_t vneg = __riscv_vneg_v_i64m2(vwide, vl);
            vint64m2_t vsel = __riscv_vmerge_vvm_i64m2(vneg, vwide, m, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vsel, vl);

            j += (int)vl;
            k += (int)vl;
        }

        {
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
            int64_t tmp = 0;
            __riscv_vse64_v_i64m1(&tmp, vsum, 1);
            acc += (long long)tmp;
        }
    } else {
        while (i <= ub1) {
            int picked = x[i++];

            if ((k % stride) == 0) {
                out[k] = picked;
            } else {
                out[k] = out[k - 1] + picked;
            }

            if (out[k] > pivot) {
                acc += out[k];
            } else {
                acc -= out[k];
            }
            k++;
        }

        while (j <= ub2) {
            int picked = x[j++];

            if ((k % stride) == 0) {
                out[k] = picked;
            } else {
                out[k] = out[k - 1] + picked;
            }

            if (out[k] > pivot) {
                acc += out[k];
            } else {
                acc -= out[k];
            }
            k++;
        }
    }

    if (score != 0) {
        *score = acc;
    }
    return k;
}
