/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2064
 * Dataset record id: teacher::codenet_4a3e43aa78aaffa4_variant_a::grounded_direct_v1
 * sample_id: codenet_4a3e43aa78aaffa4_variant_a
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
int shift_damped_stride_sum(int *arr, int n, int rounds, int stride, int threshold)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    if (n > 1 && rounds != 0) {
        int step = rounds % n;
        if (step < 0) {
            step += n;
        }

        for (int r = 0; r < step; ++r) {
            int carry = arr[n - 1];
            for (int i = n - 1; i > 0; --i) {
                int prev = arr[i - 1];
                if ((i % stride) == 0) {
                    if (prev > threshold) {
                        arr[i] = prev - threshold;
                    } else if (prev < -threshold) {
                        arr[i] = prev + threshold;
                    } else {
                        arr[i] = prev;
                    }
                } else {
                    arr[i] = prev;
                }
            }
            arr[0] = carry;
        }
    }

    int acc = 0;
    for (int i = 0; i < n; i += stride) {
        if (arr[i] >= threshold) {
            acc += arr[i];
        } else {
            acc -= arr[i];
        }
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int shift_damped_stride_sum(int *arr, int n, int rounds, int stride, int threshold)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    if (n > 1 && rounds != 0) {
        int step = rounds % n;
        if (step < 0) {
            step += n;
        }

        for (int r = 0; r < step; ++r) {
            int carry = arr[n - 1];
            for (int i = n - 1; i > 0; --i) {
                int prev = arr[i - 1];
                if ((i % stride) == 0) {
                    if (prev > threshold) {
                        arr[i] = prev - threshold;
                    } else if (prev < -threshold) {
                        arr[i] = prev + threshold;
                    } else {
                        arr[i] = prev;
                    }
                } else {
                    arr[i] = prev;
                }
            }
            arr[0] = carry;
        }
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int k = 0;
    int chunk = (int)vlmax;
    for (; k + chunk <= count; k += chunk) {
        size_t vl = vlmax;
        const int32_t *base = (const int32_t *)(arr + k * stride);
        vint32m1_t vv = (stride == 1) ? __riscv_vle32_v_i32m1(base, vl)
                                      : __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vv, threshold, vl);
        vbool32_t m_ge = __riscv_vmnot_m_b32(m_lt, vl);

        vint32m1_t vneg = __riscv_vneg_v_i32m1(vv, vl);
        vint32m1_t two_v = __riscv_vadd_vv_i32m1(vv, vv, vl);
        vint32m1_t contrib = __riscv_vadd_vv_i32m1_m(m_ge, vneg, two_v, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, contrib, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int acc = __riscv_vmv_x_s_i32m1_i32(vred);

    for (; k < count; ++k) {
        int v = arr[k * stride];
        if (v >= threshold) {
            acc += v;
        } else {
            acc -= v;
        }
    }

    return acc;
}
