/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4006
 * Dataset record id: teacher::codenet_9a314fdcbaa81dcc_variant_a::grounded_direct_v1
 * sample_id: codenet_9a314fdcbaa81dcc_variant_a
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
int count_strided_quadruple_matches(const int *arr, int len, int stride, int target) {
    int count = 0;
    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < len; i += stride) {
        int ai = *(arr + i);
        for (int j = i + stride; j < len; j += stride) {
            int aij = ai + *(arr + j);
            for (int k = j + stride; k < len; k += stride) {
                int aijk = aij + *(arr + k);
                for (int l = k + stride; l < len; l += stride) {
                    int sum4 = aijk + *(arr + l);
                    if (sum4 == target) {
                        count++;
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_matches(const int *arr, int len, int stride, int target)
{
    int count = 0;
    if (arr == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)arr;
    const int32_t target32 = (int32_t)target;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < len; i += stride) {
        int32_t ai = base[i];
        for (int j = i + stride; j < len; j += stride) {
            int32_t aij = ai + base[j];
            for (int k = j + stride; k < len; k += stride) {
                int32_t aijk = aij + base[k];
                int start = k + stride;
                if (start >= len) {
                    continue;
                }

                const size_t l_count =
                    ((size_t)(unsigned)(len - start) + (size_t)(unsigned)stride - 1u) /
                    (size_t)(unsigned)stride;
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

                for (size_t processed = 0; processed < l_count;) {
                    size_t vl = __riscv_vsetvl_e32m1(l_count - processed);
                    const int32_t *chunk_base =
                        base + start + (ptrdiff_t)processed * (ptrdiff_t)stride;
                    vint32m1_t vvals = __riscv_vlse32_v_i32m1(chunk_base, byte_stride, vl);
                    vint32m1_t vsums = __riscv_vadd_vx_i32m1(vvals, aijk, vl);
                    vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsums, target32, vl);

                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, vone, vl);

                    processed += vl;
                }

                __riscv_vsetvl_e32m1(vlmax);
                const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_max, vlmax);
                int32_t tmp = 0;
                const size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
                __riscv_vse32_v_i32m1(&tmp, vred, vl1);
                count += (int)tmp;
            }
        }
    }

    return count;
}
