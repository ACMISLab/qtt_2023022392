/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3071
 * Dataset record id: teacher::codenet_7334778b373e938f_variant_a::grounded_direct_v1
 * sample_id: codenet_7334778b373e938f_variant_a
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
int count_strided_complement_pairs(const int *arr, int n, int target, int stride, int *pair_hits) {
    int total = 0;
    int i, j;

    if (arr == 0 || pair_hits == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        pair_hits[i] = 0;
    }

    for (i = 0; i < n; i += stride) {
        const int *left_ptr = arr + i;
        int need = target - *left_ptr;

        for (j = i + stride; j < n; j += stride) {
            const int *right_ptr = arr + j;
            if (*right_ptr == need) {
                pair_hits[i] += 1;
                pair_hits[j] += 1;
                total += 1;
            } else if (*right_ptr > target) {
                pair_hits[j] -= 1;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_complement_pairs(const int *arr, int n, int target, int stride, int *pair_hits)
{
    if (arr == 0 || pair_hits == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    {
        size_t remaining = (size_t)n;
        size_t off = 0;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(pair_hits + off, v0, vl);
            off += vl;
            remaining -= vl;
        }
    }

    int total = 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += stride) {
        const int need = target - arr[i];
        const int j_start = i + stride;
        if (j_start >= n) continue;

        const int inner_count = (n - 1 - j_start) / stride + 1;
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner_count);
        const int vec = inner_count - (inner_count % (int)vlmax);

        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
        int t = 0;
        for (; t < vec; t += (int)vlmax) {
            const int *abase = arr + j_start + t * stride;
            int *pbase = pair_hits + j_start + t * stride;

            vint32m1_t vright = __riscv_vlse32_v_i32m1(abase, byte_stride, vlmax);

            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vright, need, vlmax);
            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vright, target, vlmax);
            mgt = __riscv_vmand_mm_b32(mgt, __riscv_vmnot_m_b32(meq, vlmax), vlmax);

            vcnt = __riscv_vadd_vx_i32m1_m(meq, vcnt, 1, vlmax);

            vint32m1_t vph = __riscv_vlse32_v_i32m1(pbase, byte_stride, vlmax);
            vph = __riscv_vadd_vx_i32m1_m(meq, vph, 1, vlmax);
            vph = __riscv_vsub_vx_i32m1_m(mgt, vph, 1, vlmax);
            __riscv_vsse32_v_i32m1(pbase, byte_stride, vph, vlmax);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
        int32_t match_cnt = 0;
        __riscv_vse32_v_i32m1(&match_cnt, vsum, 1);

        total += (int)match_cnt;
        pair_hits[i] += (int)match_cnt;

        for (; t < inner_count; t++) {
            int j = j_start + t * stride;
            int rv = arr[j];
            if (rv == need) {
                pair_hits[i] += 1;
                pair_hits[j] += 1;
                total += 1;
            } else if (rv > target) {
                pair_hits[j] -= 1;
            }
        }
    }

    return total;
}
