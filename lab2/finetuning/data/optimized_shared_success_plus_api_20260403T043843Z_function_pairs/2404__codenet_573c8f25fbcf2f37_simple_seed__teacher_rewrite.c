/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2404
 * Dataset record id: teacher::codenet_573c8f25fbcf2f37_simple_seed::grounded_direct_v1
 * sample_id: codenet_573c8f25fbcf2f37_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void isPrime(const long long *nums, int *out, int n){
    for(int i = 0; i < n; ++i){
        long long v = nums[i];
        int prime = (v > 1);
        prime = prime && (v == 2 || (v % 2 != 0));
        out[i] = prime;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void isPrime(const long long *nums, int *out, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));

        vint64m2_t vnums = __riscv_vle64_v_i64m2((const int64_t *)(const void *)(nums + i), vl);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i64m2_b32(vnums, 1ll, vl);
        vbool32_t m_eq2 = __riscv_vmseq_vx_i64m2_b32(vnums, 2ll, vl);

        vuint64m2_t vnums_u = __riscv_vreinterpret_v_i64m2_u64m2(vnums);
        vuint64m2_t vlsb = __riscv_vand_vx_u64m2(vnums_u, 1ull, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u64m2_b32(vlsb, 0ull, vl);

        vbool32_t m_eq2_or_odd = __riscv_vmor_mm_b32(m_eq2, m_odd, vl);
        vbool32_t m_prime = __riscv_vmand_mm_b32(m_gt1, m_eq2_or_odd, vl);

        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, 1, m_prime, vl);
        __riscv_vse32_v_i32m1((int32_t *)(const void *)(out + i), vout, vl);

        i += (int)vl;
    }
}
