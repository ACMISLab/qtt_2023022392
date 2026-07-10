/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3328
 * Dataset record id: teacher::codenet_7e856a8a3d27306b_variant_a::grounded_direct_v1
 * sample_id: codenet_7e856a8a3d27306b_variant_a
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
int count_strided_k_sums(const int *arr, int n, int k, int stride, int target) {
    if (arr == 0 || n <= 0 || k <= 0 || stride <= 0) {
        return 0;
    }

    long long reach = (long long)(k - 1) * (long long)stride;
    if (reach > (long long)n - 1) {
        return 0;
    }

    int hits = 0;
    int max_start = n - (int)reach;
    for (int start = 0; start < max_start; ++start) {
        int sum = 0;
        const int *base = arr + start;
        for (int i = 0; i < k; ++i) {
            sum += base[i * stride];
        }
        if (sum == target) {
            hits++;
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_k_sums(const int *arr, int n, int k, int stride, int target)
{
    if (arr == 0 || n <= 0 || k <= 0 || stride <= 0) {
        return 0;
    }

    long long reach = (long long)(k - 1) * (long long)stride;
    if (reach > (long long)n - 1) {
        return 0;
    }

    int hits = 0;
    int max_start = n - (int)reach;

    for (int start = 0; start < max_start; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_start - start));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < k; ++i) {
            const int *p = arr + start + i * stride;
            vint32m1_t vx = __riscv_vle32_v_i32m1(p, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vx, vl);
        }
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
        hits += (int)__riscv_vcpop_m_b32(meq, vl);

        start += (int)vl;
    }

    return hits;
}
