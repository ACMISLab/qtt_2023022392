/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4262
 * Dataset record id: teacher::codenet_a3b21801f5fd3266_variant_a::grounded_direct_v1
 * sample_id: codenet_a3b21801f5fd3266_variant_a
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
int count_strided_quadruple_sums(const int *arr, int len, int stride, int target, int *per_start) {
    if (arr == 0 || per_start == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    for (int idx = 0; idx < len; ++idx) {
        per_start[idx] = 0;
    }

    int total = 0;
    for (int i = 0; i < len; i += stride) {
        const int *pi = arr + i;
        int local_hits = 0;
        for (int j = i + stride; j < len; j += stride) {
            const int *pj = arr + j;
            int sum_ij = *pi + *pj;
            for (int k = j + stride; k < len; k += stride) {
                const int *pk = arr + k;
                int sum_ijk = sum_ij + *pk;
                for (int l = k + stride; l < len; l += stride) {
                    int s = sum_ijk + arr[l];
                    if (s == target) {
                        ++local_hits;
                        if ((l - i) > stride * 2) {
                            total += 2;
                        } else {
                            total += 1;
                        }
                    }
                }
            }
        }
        per_start[i] = local_hits;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_sums(const int *arr, int len, int stride, int target, int *per_start)
{
    if (arr == 0 || per_start == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    for (int idx = 0; idx < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - idx));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(per_start + idx, vzero, vl);
        idx += (int)vl;
    }

    int total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < len; i += stride) {
        const int *pi = arr + i;
        int local_hits = 0;

        for (int j = i + stride; j < len; j += stride) {
            const int *pj = arr + j;
            int sum_ij = *pi + *pj;

            for (int k = j + stride; k < len; k += stride) {
                const int *pk = arr + k;
                int sum_ijk = sum_ij + *pk;
                int l0 = k + stride;
                if (l0 >= len) {
                    continue;
                }

                int count = (len - l0 + stride - 1) / stride;
                int key = target - sum_ijk;
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
                int t = 0;
                while (t < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
                    const int *base = arr + l0 + t * stride;
                    vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vs, key, vl);
                    vacc = __riscv_vadd_vx_i32m1_m(m, vacc, 1, vl);

                    t += (int)vl;
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                int32_t hits_buf[1];
                __riscv_vse32_v_i32m1(hits_buf, vred, 1);
                local_hits += hits_buf[0];
                total += hits_buf[0] * 2;
            }
        }

        per_start[i] = local_hits;
    }

    return total;
}
