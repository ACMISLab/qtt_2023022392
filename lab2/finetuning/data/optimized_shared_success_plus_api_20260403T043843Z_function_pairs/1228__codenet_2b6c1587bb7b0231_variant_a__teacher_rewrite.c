/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1228
 * Dataset record id: teacher::codenet_2b6c1587bb7b0231_variant_a::grounded_direct_v1
 * sample_id: codenet_2b6c1587bb7b0231_variant_a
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
int reduce_strided_unique(const int *x, int n, int stride, int threshold, int *sum_out) {
    if (x == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int sum = 0;
    int unique_count = 0;

    for (int i = 0; i < n; i += stride) {
        int v = *(x + i);
        int repeated = 0;

        for (int j = i - stride; j >= 0; j -= stride) {
            if (*(x + j) == v) {
                repeated = 1;
                break;
            }
        }

        if (!repeated) {
            unique_count++;
            if ((v & 1) == 0 && v > threshold) {
                sum += v;
            } else if (v > threshold) {
                sum += v - threshold;
            } else {
                sum -= (threshold - v);
            }
        } else if (v > threshold) {
            sum += 1;
        }
    }

    *sum_out = sum;
    return unique_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_unique(const int *x, int n, int stride, int threshold, int *sum_out)
{
    void *malloc(size_t);
    void free(void *);

    if (x == 0 || sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int count = 1 + (n - 1) / stride;

    int *rep = (int *)malloc((size_t)count * sizeof(int));
    if (!rep) {
        int sum = 0;
        int unique_count = 0;
        for (int i = 0; i < n; i += stride) {
            int v = x[i];
            int repeated = 0;
            for (int j = i - stride; j >= 0; j -= stride) {
                if (x[j] == v) {
                    repeated = 1;
                    break;
                }
            }

            if (!repeated) {
                unique_count++;
                if ((v & 1) == 0 && v > threshold) {
                    sum += v;
                } else {
                    sum += v - threshold;
                }
            } else if (v > threshold) {
                sum += 1;
            }
        }
        *sum_out = sum;
        return unique_count;
    }

    size_t cap = 1;
    while (cap < (size_t)count * 2u) {
        cap <<= 1;
    }

    int *keys = (int *)malloc(cap * sizeof(int));
    unsigned char *used = (unsigned char *)malloc(cap);
    if (!keys || !used) {
        free(rep);
        free(keys);
        free(used);

        int sum = 0;
        int unique_count = 0;
        for (int i = 0; i < n; i += stride) {
            int v = x[i];
            int repeated = 0;
            for (int j = i - stride; j >= 0; j -= stride) {
                if (x[j] == v) {
                    repeated = 1;
                    break;
                }
            }

            if (!repeated) {
                unique_count++;
                if ((v & 1) == 0 && v > threshold) {
                    sum += v;
                } else {
                    sum += v - threshold;
                }
            } else if (v > threshold) {
                sum += 1;
            }
        }
        *sum_out = sum;
        return unique_count;
    }

    for (size_t i = 0; i < cap; ++i) {
        used[i] = 0;
    }

    int unique_count = 0;
    for (int k = 0; k < count; ++k) {
        int v = x[(ptrdiff_t)k * (ptrdiff_t)stride];
        size_t h = (size_t)((unsigned int)v) * 2654435761u;
        size_t pos = h & (cap - 1u);

        while (used[pos]) {
            if (keys[pos] == v) {
                rep[k] = 1;
                goto next_elem;
            }
            pos = (pos + 1u) & (cap - 1u);
        }

        used[pos] = 1;
        keys[pos] = v;
        rep[k] = 0;
        unique_count++;

    next_elem:
        ;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        vint32m1_t vx =
            __riscv_vlse32_v_i32m1(x + (ptrdiff_t)k * (ptrdiff_t)stride, byte_stride, vl);
        vint32m1_t vrep = __riscv_vle32_v_i32m1(rep + k, vl);

        vbool32_t mrep = __riscv_vmsne_vx_i32m1_b32(vrep, 0, vl);
        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vx, threshold, vl);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
        vbool32_t mgt_even = __riscv_vmand_mm_b32(mgt, meven, vl);

        vint32m1_t vbase = __riscv_vsub_vx_i32m1(vx, threshold, vl);
        vint32m1_t vuniq = __riscv_vmerge_vvm_i32m1(vbase, vx, mgt_even, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vrepeat = __riscv_vmerge_vxm_i32m1(vzero, 1, mgt, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vuniq, vrepeat, mrep, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);
        k += (int)vl;
    }

    vint32m1_t vzero_red = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero_red, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);

    free(rep);
    free(keys);
    free(used);

    *sum_out = sum;
    return unique_count;
}
